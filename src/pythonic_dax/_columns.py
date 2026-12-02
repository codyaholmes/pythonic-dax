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
from .objects import Cardinality, CrossFilter, Table
from .types import DaxType

if TYPE_CHECKING:
    from ._evaluate import Evaluator, Value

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


# --- tables built in each row ---------------------------------------------------------

# Functions whose result depends on how a filter got there (a group-by column against a
# row's filter, or the filters outside the query), not only on the filter context.
_SCOPE_FNS = frozenset(
    {"ALLSELECTED", "ISINSCOPE", "SELECTEDMEASURE", "SELECTEDMEASURENAME",
     "ISSELECTEDMEASURE", "SELECTEDMEASUREFORMATSTRING", "EARLIER", "EARLIEST", "RAND",
     "RANDBETWEEN"}
)  # fmt: skip


def precompute_tables(
    ev: Evaluator,
    home: Table,
    steps: list[tuple[str, Any]],
    body: Any,
    shared: dict[int, Any],
) -> dict[int, tuple[Any, list[Any]]]:
    """Per-row tables computed once for all rows, keyed by node id.

    A table built in each row after context transition, such as
    ``CALCULATETABLE(SUMMARIZECOLUMNS(Patients[Acct], Invoices[Id], ...), <filters>)``
    or ``SUMMARIZE(RELATEDTABLE(Lines), Lines[Plan])``, is the same as one table
    grouped also by the home table's columns, cut into the rows of each home row.
    The transition filters every column of the row (checked in Power BI Desktop);
    the CALCULATETABLE filters replace the ones on their columns, so the rest (``R``)
    stay. A group context of the one table (R = r, the group-by values, the filters)
    is then exactly the context the row with R = r would make, so each row's table is
    the one table's rows with that row's values in R, without the extra columns.

    The transition also filters the tables the home row looks up (its expanded
    table), which the one table's grouping doesn't. So for SUMMARIZECOLUMNS the home
    table must look up nothing, and for SUMMARIZE the summarized table must not reach
    those tables other than through the home table. Also every active relationship
    filters one way, the CALCULATETABLE filters are True/False filters that see no context, and
    nothing in the table depends on how a filter was set (ALLSELECTED, ISINSCOPE).
    """
    if not _vector.ENABLED or not _one_way(ev):
        return {}
    known = set(shared)
    candidates: list[Any] = []
    for _, value in steps:
        if getattr(value, "kind", None) == "table" and id(value) not in known:
            candidates.append(value)
    candidates += [n for n in _table_candidates(body)]
    found: dict[int, tuple[Any, list[Any]]] = {}
    for candidate in candidates:
        try:
            frames = _per_row_tables(ev, home, candidate, shared)
        except Exception:
            continue  # the row-by-row path gives Power BI's answer or error
        if frames is not None:
            found[id(candidate)] = (candidate, frames)
    return found


def _table_candidates(node: Any) -> list[Any]:
    """Table arguments of the iterators and aggregations at the top of a formula."""
    result: list[Any] = []

    def walk(n: Any) -> None:
        if isinstance(n, VarBlock):
            for _, value in n.variables:
                if getattr(value, "kind", None) == "table":
                    result.append(value)
                else:
                    walk(value)
            walk(n.body)
        elif isinstance(n, UnaryOp):
            walk(n.operand)
        elif isinstance(n, BinaryOp):
            walk(n.left)
            walk(n.right)
        elif isinstance(n, Call):
            for a in n.args:
                if isinstance(a, TableCall) and a.name in ("CALCULATETABLE", "SUMMARIZE"):
                    result.append(a)
                elif not isinstance(a, _Omitted) and getattr(a, "kind", None) == "scalar":
                    walk(a)

    walk(node)
    return result


def _outer_vars_ok(node: Any, shared: dict[int, Any]) -> bool:
    """Every variable the node reads is defined inside it or is the same in every row."""
    from .expr import TableVarBlock, TableVarRef, VarRef

    inner = {
        id(v)
        for n in node.walk()
        if isinstance(n, VarBlock | TableVarBlock)
        for _, v in n.variables
    }
    for n in node.walk():
        if (
            isinstance(n, VarRef | TableVarRef)
            and id(n.value) not in inner
            and id(n.value) not in shared
        ):
            return False
        if getattr(n, "name", None) in _SCOPE_FNS:
            return False
    return True


def _per_row_tables(
    ev: Evaluator, home: Table, node: Any, shared: dict[int, Any]
) -> list[Any] | None:
    from ._build import row_context_columns
    from ._evaluate import Context, Frame

    if not isinstance(node, TableCall) or not _outer_vars_ok(node, shared):
        return None
    filters: list[Any] = []
    inner: Any = node
    if node.name == "CALCULATETABLE":
        inner, filters = node.args[0], list(node.args[1:])
        if not isinstance(inner, TableCall):
            return None
        for f in filters:
            if not ev.fixed_condition(f):
                return None
    replaced: set[int] = set()
    for f in filters:
        for c in row_context_columns(f):
            if ev._clears_table(c):
                return None
            replaced.add(id(c))
    storage = ev.storage
    present = [c for c in storage.present_columns(home) if c is not ev.computing]
    kept = [c for c in present if id(c) not in replaced]
    looked_up = _reach(ev, home, None) - {id(home)}
    if inner.name == "SUMMARIZECOLUMNS" and node is not inner:
        if looked_up:
            return None
        args = list(inner.args)
        k = 0
        while k < len(args) and is_column(args[k]):
            k += 1
        rest = args[k:]
        if not rest or len(rest) % 2 or any(getattr(a, "kind", None) == "table" for a in rest):
            return None  # group-by helpers, filter tables, or no expressions
        group = args[:k]
        extra = [c for c in kept if not any(c is g for g in group)]
        rebuilt: Any = TableCall("SUMMARIZECOLUMNS", [*extra, *group, *rest])
    elif inner.name == "SUMMARIZE":
        source, cols = inner.args[0], list(inner.args[1:])
        if not cols or not all(is_column(c) for c in cols):
            return None
        if isinstance(source, TableCall) and source.name in ("RELATEDTABLE", "CALCULATETABLE"):
            if len(source.args) != 1:
                return None
            source = source.args[0]
        if not isinstance(source, Table):
            return None
        if looked_up & _reach(ev, source, home):
            return None  # it sees the home row's looked-up rows some other way
        if node is inner and not isinstance(inner.args[0], TableCall):
            return None  # SUMMARIZE(X, ...) in a row context: no transition at all
        extra = [c for c in kept if not any(c is g for g in cols)]
        rebuilt = TableCall("SUMMARIZE", [source, *extra, *cols])
    else:
        return None
    if filters:
        rebuilt = TableCall("CALCULATETABLE", [rebuilt, *filters])

    ext = storage.ext(home)
    for c in kept:
        if c.data_type is DaxType.DECIMAL and ext[c.name].is_nan().any():
            return None
    whole = ev.to_frame(ev.table(rebuilt, Context(env=dict(shared))))
    positions = []
    for c in kept:
        i = whole.find(c)
        if i is None:
            return None
        positions.append(i)
    drop = set(range(len(extra)))  # the added columns come first
    columns = [col for i, col in enumerate(whole.columns) if i not in drop]
    by_key: dict[tuple[Any, ...], list[list[Any]]] = {}
    for row in whole.rows:
        key = tuple(_fold(row[i]) for i in positions)
        by_key.setdefault(key, []).append([v for i, v in enumerate(row) if i not in drop])
    real = int(storage.real_rows(home).sum())
    names = [c.name for c in kept]
    result = []
    for values in ext.select(names).head(real).iter_rows():
        rows = by_key.get(tuple(_fold(v) for v in values), [])
        result.append(Frame(columns, [list(r) for r in rows], whole.filterable))
    return result


def _reach(ev: Evaluator, start: Table, avoid: Table | None) -> set[int]:
    """The tables ``start`` looks up through active relationships (itself included),
    without going through ``avoid``."""
    seen = {id(start)}
    frontier = [start]
    while frontier:
        table = frontier.pop()
        for _many, one in ev._expansion_steps(table, FilterContext()):
            other = one.table
            if other is avoid or id(other) in seen:
                continue
            seen.add(id(other))
            frontier.append(other)
    return seen


def _fold(value: Any) -> Any:
    """A value as a filter compares it: text without case."""
    return value.lower() if isinstance(value, str) else value
