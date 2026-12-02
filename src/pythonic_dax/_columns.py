"""Calculated-column aggregations computed for every row at once.

A calculated column such as ``COUNTROWS(RELATEDTABLE(Invoices))`` on Patients is, by
DAX's rules, a context transition per row followed by an aggregation over the rows the
new filter context lets through. Done row by row, that is one filter context, one
visibility pass and one aggregation per row. This module computes such aggregations
for all rows with one Polars ``group_by``, the way Power BI's storage engine would.

Exactness rests on the same fact as ``_batch.py``: when every active relationship
filters only from its one side to its many side, a row of a table is visible exactly
when, for each table that is filtered, the row it looks up there (through
many-to-one relationships) is allowed. Context transition on a row of the home table
H filters H to the rows with the same values in every column, and each table on the
one side of H (its expanded table) to the row that H's row looks up. So the aggregated
table X sees a row x for H's row i exactly when, for each table T that both H and X
look up, x's row in T is i's row in T (for T = H itself, the same values as i).

Only aggregations evaluated straight in the row's own context are handled (not inside
an iterator, or under a CALCULATE with filters), so the outer filter context is empty.
Anything outside these shapes, or close to an edge (relationships that filter both
ways, several paths to a table, null keys on a one side), leaves the expression to the
row-by-row path, which gives Power BI's answer or error.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl

from . import _vector
from ._filters import FilterContext, normalized
from ._vector import COLUMN_AGGREGATIONS, ITERATORS, NoVector
from .expr import BinaryOp, Call, TableCall, UnaryOp, VarBlock, _Omitted, is_column, is_measure
from .objects import Cardinality, CrossFilter
from .types import DaxType

if TYPE_CHECKING:
    from ._evaluate import Evaluator, Value
    from .objects import Table

# Calls whose arguments are evaluated in the caller's context (row context included),
# so an aggregation found among their arguments still runs in the row's own context.
_PASS_THROUGH = frozenset(
    {"IF", "DIVIDE", "COALESCE", "AND", "OR", "NOT", "ISBLANK", "ABS", "INT", "ROUND",
     "SWITCH", "IFERROR", "FORMAT", "CONCATENATE", "MAX", "MIN", "BLANK", "TRUE", "FALSE"}
)  # fmt: skip


class _Skip(Exception):
    """Not a shape this module computes exactly."""


def precompute(ev: Evaluator, home: Table, node: Any) -> dict[int, tuple[Any, list[Value]]]:
    """For each aggregation in ``node`` that runs in the row's own context and that this
    module can compute, its value in every real row of ``home`` (keyed by node id)."""
    if not _vector.ENABLED or not _one_way(ev):
        return {}
    found: dict[int, tuple[Any, list[Value]]] = {}
    try:
        group = _Home(ev, home)
    except (_Skip, NoVector):
        return {}
    except Exception:
        return {}  # the row-by-row path raises Power BI's error, if any
    for candidate in _candidates(node):
        if id(candidate) in found:
            continue
        try:
            values = group.values(candidate)
        except (_Skip, NoVector):
            continue
        except Exception:
            continue
        found[id(candidate)] = (candidate, values)
    return found


def _one_way(ev: Evaluator) -> bool:
    for rel in ev.model.relationships:
        if rel.cardinality is Cardinality.MANY_TO_MANY:
            return False
        if rel.is_active and (
            rel.cardinality is not Cardinality.MANY_TO_ONE or rel.cross_filter is CrossFilter.BOTH
        ):
            return False
    return True


def _candidates(node: Any) -> list[Any]:
    """Nodes evaluated directly in the calculated column's row context."""
    result: list[Any] = []

    def walk(n: Any) -> None:
        if isinstance(n, VarBlock):
            for _, value in n.variables:
                if getattr(value, "kind", None) != "table":
                    walk(value)
            walk(n.body)
        elif isinstance(n, UnaryOp):
            walk(n.operand)
        elif isinstance(n, BinaryOp):
            walk(n.left)
            if n.op != "IN":
                walk(n.right)
        elif is_measure(n):
            result.append(n)
        elif isinstance(n, Call):
            if n.name in ("CALCULATE", "COUNTROWS", "RELATED", *ITERATORS):
                result.append(n)
            elif n.name in _PASS_THROUGH:
                for a in n.args:
                    if not isinstance(a, _Omitted) and getattr(a, "kind", None) == "scalar":
                        walk(a)

    walk(node)
    return result


class _Home:
    """The home table of a calculated column, with each row's lookups."""

    def __init__(self, ev: Evaluator, home: Table) -> None:
        self.ev = ev
        self.home = home
        storage = ev.storage
        ext = storage.ext(home)
        real = storage.real_rows(home)
        present = [c for c in storage.present_columns(home) if c is not ev.computing]
        if not present:
            raise _Skip
        for c in present:
            storage.check_text(c, case_ok=True)  # the transition makes the same check
            if c.data_type is DaxType.DECIMAL and ext[c.name].is_nan().any():
                raise _Skip
        # Rows with the same values in every column are filtered together.
        keys = ext.select(
            [normalized(c).alias(f"k{i}") for i, c in enumerate(present)]
        ).with_row_index("__i")
        group = keys.select(pl.col("__i").min().over([f"k{i}" for i in range(len(present))]))
        self.group = group.to_series().alias("__g")  # over ext rows
        self.real = real
        self.lookups = self._closure(home)  # table id -> (table, index over ext rows)
        for table, _ in self.lookups.values():
            if table is home:
                continue
            self._check_one_side(table)
        self._closures: dict[int, dict[int, tuple[Table, pl.Series]]] = {}

    def _check_one_side(self, table: Table) -> None:
        for rel in self.ev.model.relationships:
            if rel.to_table is table and rel.is_active:
                key = self.ev.storage.ext(table).filter(self.ev.storage.real_rows(table))
                if key[rel.to_column.name].null_count():
                    raise _Skip

    def _closure(self, start: Table) -> dict[int, tuple[Table, pl.Series]]:
        """Each table ``start`` looks up through active many-to-one relationships, with
        the index of the looked-up row for each row of ``start`` (null: none)."""
        storage = self.ev.storage
        height = storage.ext(start).height
        identity = pl.Series("i", range(height), dtype=pl.UInt32)
        result: dict[int, tuple[Table, pl.Series]] = {id(start): (start, identity)}
        frontier = [(start, identity)]
        while frontier:
            table, index = frontier.pop()
            for many, one in self.ev._expansion_steps(table, FilterContext()):
                rel = self.ev._relationship(many, one)
                step = storage.many_to_one(rel).cast(pl.UInt32)
                composed = step.gather(index)
                other = one.table
                if id(other) in result:
                    raise _Skip  # two paths to one table
                result[id(other)] = (other, composed)
                frontier.append((other, composed))
        return result

    def values(self, node: Any) -> list[Value]:
        if isinstance(node, Call) and node.name == "RELATED":
            return self._related(node.args[0])
        table, call = self._aggregation(node)
        from ._batch import _Batch, _Spec

        batch = _Batch(self.ev)
        spec = batch._spec(call)
        if spec is None or spec.table is not table:
            raise _Skip
        storage = self.ev.storage
        if id(table) not in self._closures:
            self._closures[id(table)] = self._closure(table)
        theirs = self._closures[id(table)]
        shared = [tid for tid in theirs if tid in self.lookups]
        x_real = storage.real_rows(table)
        x_keys = []
        h_keys = []
        for n, tid in enumerate(shared):
            x_index = theirs[tid][1]
            h_index = self.lookups[tid][1]
            if tid == id(self.home):
                x_index = self.group.gather(x_index)
                h_index = self.group
            x_keys.append(x_index.alias(f"t{n}"))
            h_keys.append(h_index.alias(f"t{n}"))
        values, agg = batch._values(_Spec(spec.node, spec.table, spec.source, spec.name), x_real)
        names = [f"t{n}" for n in range(len(shared))]
        frame = pl.DataFrame([values, *(k.filter(x_real) for k in x_keys)])
        parts = agg.on("v", "a")
        empty = agg.finish(tuple(frame.clear().select(parts).row(0)))
        h_real = self.real
        if not names:
            # Nothing H's row filters reaches the table: the same value in every row.
            value = agg.finish(tuple(frame.select(parts).row(0)))
            return [value] * int(h_real.sum())
        grouped = frame.drop_nulls(names).group_by(names).agg([*parts, pl.lit(True).alias("__hit")])
        rows = pl.DataFrame(h_keys).filter(h_real)
        joined = rows.join(grouped, on=names, how="left", maintain_order="left")
        hit = joined["__hit"].to_list()
        cols = [joined[f"a{i}"].to_list() for i in range(len(agg.exprs))]
        return [
            agg.finish(r) if h else empty for r, h in zip(zip(*cols, strict=True), hit, strict=True)
        ]

    def _related(self, column: Any) -> list[Value]:
        """RELATED of a column, for every row: a lookup along the relationship path."""
        ev = self.ev
        if not is_column(column) or column.table is self.home or not int(self.real.sum()):
            raise _Skip
        for here, _ in ev.related_path(self.home, column.table):
            ev.storage.check_text(here)  # the checks the row-by-row path makes
        ev.storage.check_text(column)
        index = _vector.related_index(ev, self.home, column.table).filter(self.real)
        values = ev.storage.ext(column.table)[column.name].gather(index)
        result: list[Value] = values.to_list()
        return result

    def _aggregation(self, node: Any) -> tuple[Table, Any]:
        """The table aggregated and an equivalent aggregation call over that table, in
        the filter context the row's transition makes."""
        if is_measure(node):
            expression = node.expression
            if not isinstance(expression, Call):
                raise _Skip
            return self._plain(expression)
        if not isinstance(node, Call):
            raise _Skip
        if node.name == "CALCULATE":
            if len(node.args) != 1:
                raise _Skip  # filter arguments: left to the formula engine
            inner = node.args[0]
            if is_measure(inner):
                return self._aggregation(inner)
            if not isinstance(inner, Call):
                raise _Skip
            return self._plain(inner)
        # COUNTROWS(RELATEDTABLE(X)), SUMX(RELATEDTABLE(X), ...): RELATEDTABLE is
        # CALCULATETABLE(X), and CALCULATETABLE(X) with no filters is the same.
        if not node.args or not isinstance(node.args[0], TableCall):
            raise _Skip
        source = node.args[0]
        if source.name not in ("RELATEDTABLE", "CALCULATETABLE") or len(source.args) != 1:
            raise _Skip
        table: Any = source.args[0]
        if not getattr(table, "is_table_ref", False):
            raise _Skip
        return table, Call(node.name, [table, *node.args[1:]])

    def _plain(self, call: Call) -> tuple[Table, Any]:
        """An aggregation of a model table's visible rows (in the transition's context)."""
        args: list[Any] = call.args
        if call.name in COLUMN_AGGREGATIONS and len(args) == 1 and is_column(args[0]):
            return args[0].table, call
        if call.name == "COUNTROWS" and len(args) == 1 and getattr(args[0], "is_table_ref", False):
            return args[0], call
        if call.name in ITERATORS and len(args) == 2 and getattr(args[0], "is_table_ref", False):
            return args[0], call
        raise _Skip
