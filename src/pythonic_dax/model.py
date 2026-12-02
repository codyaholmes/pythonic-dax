"""The semantic model: tables, relationships and measures, with Power BI's rules."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import polars as pl

from ._names import NameMap
from ._special import _orders
from .errors import DaxError, ModelError, NotSupportedError
from .expr import Keyword, _Omitted, coerce_any, columns_in, is_column, measures_in
from .objects import (
    Cardinality,
    Column,
    CrossFilter,
    Measure,
    Relationship,
    Table,
    duplicate_count,
)
from .sources import Source, as_source
from .types import DaxType, case_first_spellings


class Model:
    """A Power BI style semantic model.

    >>> model = pdax.Model(description="Exam revenue model")
    >>> Exams = model.add_table("Exams", Parquet("exams.parquet"), description="One row per exam.")
    >>> Exams["VOID_FL"].set(description="A flag for voids.")
    """

    def __init__(
        self,
        *,
        description: str | None = None,
        culture: str = "en-US",
        text_spellings: str = "refuse",
    ) -> None:
        if text_spellings not in ("refuse", "first"):
            raise ValueError('text_spellings must be "refuse" or "first"')
        self.description = description
        self.culture = culture
        self.text_spellings = text_spellings
        """How text values that differ only by case or trailing spaces are handled.

        When Power BI loads a table it trims trailing spaces from text (always done
        here too) and stores one spelling for values that differ only by case: the one
        it loads first. ``"refuse"`` (the default) raises :class:`NotSupportedError`
        where such values would show, since the load order decides the spelling.
        ``"first"`` keeps the first spelling in each loaded column's row order for
        every row, which matches Power BI when it loads the rows in the same order (one
        partition, rows as the source returns them).

        Calculated columns and tables keep their trailing spaces, but Power BI also
        stores one spelling for their text that differs only by case: the first in row
        order. That is done where the row order is known: on a loaded table with
        ``"first"``, and on a calculated table built by DATATABLE. Elsewhere such text
        is refused where it would show."""
        self.annotations: dict[str, str] = {}
        self._tables: NameMap[Table] = NameMap("table")
        self._measures: NameMap[Measure] = NameMap("measure")
        self._relationships: list[Relationship] = []
        # Calculated columns and tables, in the order they were added. Each can only
        # use objects added before it, so this order is safe to recompute in.
        self._calculated: list[Column | Table] = []
        self.import_notes: list[str] = []
        """What an import (:func:`pythonic_dax.from_tmdl`) left out or couldn't build."""

    # --- tables ---------------------------------------------------------------

    def add_table(
        self,
        name: str,
        data: Any,
        *,
        columns: dict[str, dict[str, Any]] | None = None,
        description: str | None = None,
        display_name: str | None = None,
        is_hidden: bool = False,
        annotations: dict[str, str] | None = None,
    ) -> Table:
        """Add a table from a DataFrame, a LazyFrame or a source.

        ``data`` is a Polars or pandas DataFrame, or a source from
        :mod:`pythonic_dax.sources` (``Parquet``, ``CSV``, ``Database``, ``DatabaseURI``).
        ``columns`` sets per-column properties, including ``data_type`` to override
        the inferred DAX type::

            columns={"Price": {"data_type": "currency", "format_string": "$#,0.00"}}
        """
        _check_name(name, "table")
        if name in self._tables:
            raise ModelError(f"a table named {self._tables[name].name!r} already exists")

        column_props = {k: dict(v) for k, v in (columns or {}).items()}
        column_types = {
            col: DaxType(props.pop("data_type"))
            for col, props in column_props.items()
            if "data_type" in props
        }

        table = Table(self, name, as_source(data))
        table._load(column_types, first_load=True)
        for col_name in column_types:
            table[col_name]  # raises KeyError for a typo in `columns`
        for col_name, props in column_props.items():
            table[col_name].set(**props)
        table.set(
            description=description,
            display_name=display_name,
            is_hidden=is_hidden,
            annotations=dict(annotations or {}),
        )
        self._tables.add(name, table)
        return table

    def add_calculated_table(
        self,
        name: str,
        expression: Any,
        *,
        columns: dict[str, dict[str, Any]] | None = None,
        description: str | None = None,
        display_name: str | None = None,
        is_hidden: bool = False,
        annotations: dict[str, str] | None = None,
    ) -> Table:
        """Add a calculated table: a table expression evaluated when the model loads.

        As in Power BI, it is evaluated with no filters and recomputed by
        :meth:`refresh`. Its columns take the names of the expression's columns, so
        ``ADDCOLUMNS(CALENDAR(...), "Year", YEAR([Date]))`` gives ``Date`` and ``Year``::

            dates = CALENDAR(DATE(2024, 1, 1), DATE(2024, 12, 31))
            Dates = model.add_calculated_table("Dates", dates)

        ``columns`` sets per-column properties, as in :meth:`add_table`. A
        ``source_column`` property picks the expression column by its full name, such
        as ``"Product[Color]"`` or ``"[Year]"``, for a model column with another name.
        """
        _check_name(name, "table")
        if name in self._tables:
            raise ModelError(f"a table named {self._tables[name].name!r} already exists")
        node = coerce_any(expression)
        if node.kind != "table":
            raise DaxError(f"a calculated table needs a table expression, not {node.to_dax()}")
        for col in columns_in(node):
            if col.table.model is not self:
                raise ModelError(f"{col.ref} belongs to a different model")

        column_props = {k: dict(v) for k, v in (columns or {}).items()}
        renames = {
            props.pop("source_column"): col_name
            for col_name, props in column_props.items()
            if "source_column" in props
        }
        source = _CalculatedTable(self, node, renames)
        frame = source.load()
        column_types = {c: _storage_type(frame.schema[c]) for c in frame.columns}
        for col_name, props in column_props.items():
            if "data_type" in props:
                column_types[col_name] = DaxType(props.pop("data_type"))
        table = Table(self, name, source)
        source.frame = frame  # reuse the evaluation done above
        table._load(column_types, first_load=True)
        table.expression = node
        for col_name, props in column_props.items():
            table[col_name].set(**props)
        table.set(
            description=description,
            display_name=display_name,
            is_hidden=is_hidden,
            annotations=dict(annotations or {}),
        )
        self._tables.add(name, table)
        self._calculated.append(table)
        return table

    @property
    def tables(self) -> list[Table]:
        return list(self._tables)

    def table(self, name: str) -> Table:
        """Look up a table by name, ignoring case."""
        return self._tables[name]

    def refresh(self) -> None:
        """Reload every table from its source, like a Power BI dataset refresh.

        Column types and metadata are kept. Relationships, sort-by columns and date
        tables are validated again, and nothing changes if validation fails.
        """
        saved = {t.name: t._data for t in self._tables}
        try:
            for table in self._tables:
                if not table.is_calculated:
                    table._load({}, first_load=False)
            for rel in self._relationships:
                rel._invalidate()
            for item in self._calculated:
                if isinstance(item, Table):
                    item._load({}, first_load=False)
                else:
                    self._compute_column(item)
                for rel in self._relationships:
                    rel._invalidate()
            for rel in self._relationships:
                rel._invalidate()
                _check_keys(rel)
            for table in self._tables:
                for col in table.columns:
                    if col.sort_by_column is not None:
                        col.sort_by_column = col.sort_by_column
                if table.date_column is not None:
                    table.mark_as_date_table(table.date_column)
        except Exception:
            for table in self._tables:
                table._data = saved[table.name]
            for rel in self._relationships:
                rel._invalidate()
            raise

    # --- relationships ----------------------------------------------------------

    def add_relationship(
        self,
        from_column: Column,
        to_column: Column,
        *,
        cardinality: Cardinality | str = Cardinality.MANY_TO_ONE,
        cross_filter: CrossFilter | str = CrossFilter.SINGLE,
        active: bool = True,
        name: str | None = None,
        description: str | None = None,
        rely_on_referential_integrity: bool = False,
    ) -> Relationship:
        """Relate a column on the many side to a column on the one side.

        Follows Power BI's rules:

        * The one side can't have duplicate keys (text is compared without case).
          If the columns are given the wrong way round, they are swapped, as Power BI
          Desktop does.
        * Both columns must have the same data type.
        * One-to-one relationships always filter both ways.
        * Only one active filter path may exist between two tables. Add a second
          relationship with ``active=False`` and use it through ``USERELATIONSHIP``.
        """
        cardinality = Cardinality(cardinality)
        cross_filter = CrossFilter(cross_filter)

        for col in (from_column, to_column):
            if col.table.model is not self or self._tables.get(col.table.name) is not col.table:
                raise ModelError(f"{col.ref} is not a column of this model")
        if from_column.table is to_column.table:
            raise ModelError("a relationship must connect two different tables")
        mixed = {from_column.data_type, to_column.data_type} == {DaxType.STRING, DaxType.INTEGER}
        if from_column.data_type is not to_column.data_type and not mixed:
            raise ModelError(
                f"{from_column.ref} is {from_column.data_type.value} but {to_column.ref} is "
                f"{to_column.data_type.value}: related columns must have the same data type"
            )
        if cardinality is Cardinality.MANY_TO_MANY:
            raise NotSupportedError("many-to-many relationships")

        swap = (
            cardinality is Cardinality.MANY_TO_ONE
            and duplicate_count(to_column) > 0
            and duplicate_count(from_column) == 0
        )
        if swap:  # the columns were given one side first: flip them, as Power BI Desktop does
            from_column, to_column = to_column, from_column
        if cardinality is Cardinality.ONE_TO_ONE:
            cross_filter = CrossFilter.BOTH

        rel = Relationship(
            self,
            from_column,
            to_column,
            cardinality,
            cross_filter,
            active,
            name or f"{from_column.table.name}_{from_column.name}_{to_column.table.name}",
            rely_on_referential_integrity,
        )
        rel.set(description=description)
        _check_keys(rel)
        if active:
            self._check_ambiguity([*self._relationships, rel], rel)
        self._relationships.append(rel)
        return rel

    @property
    def relationships(self) -> list[Relationship]:
        return list(self._relationships)

    def set_active(self, relationship: Relationship, active: bool = True) -> None:
        """Make a relationship the active (default) one, or inactive."""
        if relationship not in self._relationships:
            raise ModelError("that relationship is not part of this model")
        if active and not relationship.is_active:
            relationship.is_active = True
            try:
                self._check_ambiguity(self._relationships, relationship)
            except ModelError:
                relationship.is_active = False
                raise
        else:
            relationship.is_active = active

    def _check_ambiguity(self, relationships: list[Relationship], new: Relationship) -> None:
        """Reject a second active filter path between any two tables, as Power BI does."""
        active = [r for r in relationships if r.is_active]

        same_pair = [
            r
            for r in active
            if r is not new
            and {r.from_table.name, r.to_table.name} == {new.from_table.name, new.to_table.name}
        ]
        if same_pair:
            raise ModelError(
                f"there is already an active relationship between {new.from_table.ref} and "
                f"{new.to_table.ref} ({same_pair[0].from_column.ref} to "
                f"{same_pair[0].to_column.ref}). Add this one with active=False and use it "
                "through USERELATIONSHIP"
            )

        # Filters flow from the one side to the many side, and back too when the
        # relationship filters both ways. Two different routes from one table to
        # another make the model ambiguous.
        edges: dict[str, list[str]] = defaultdict(list)
        for r in active:
            edges[r.to_table.name.casefold()].append(r.from_table.name.casefold())
            if r.cross_filter is CrossFilter.BOTH:
                edges[r.from_table.name.casefold()].append(r.to_table.name.casefold())

        for start in list(edges):
            counts: dict[str, int] = defaultdict(int)

            def walk(node: str, seen: frozenset[str], counts: dict[str, int] = counts) -> None:
                for nxt in edges.get(node, []):
                    if nxt in seen:
                        continue
                    counts[nxt] += 1
                    walk(nxt, seen | {nxt})

            walk(start, frozenset({start}))
            for target, n in counts.items():
                if n > 1:
                    src, dst = self._tables[start].name, self._tables[target].name
                    raise ModelError(
                        f"making this relationship active would create more than one filter "
                        f"path from {src!r} to {dst!r}, which Power BI doesn't allow. Add it "
                        "with active=False and use it through USERELATIONSHIP"
                    )

    # --- measures --------------------------------------------------------------

    def add_measure(
        self,
        name: str,
        expression: Any,
        *,
        table: Table | str | None = None,
        description: str | None = None,
        display_name: str | None = None,
        format_string: str | None = None,
        display_folder: str | None = None,
        is_hidden: bool = False,
        data_category: str | None = None,
        annotations: dict[str, str] | None = None,
    ) -> Measure:
        """Add a measure and return it, ready to use in other expressions.

        ``table`` is the measure's home table, as in Power BI. It defaults to the first
        table in the model. Measure names are unique across the model (ignoring case)
        and can't match a column name in the home table.
        """
        _check_name(name, "measure")
        if not self._tables:
            raise ModelError("add a table before adding measures: every measure has a home table")
        if isinstance(table, str):
            home = self._tables[table]
        else:
            home = table if table is not None else self.tables[0]
        if self._tables.get(home.name) is not home:
            raise ModelError(f"{home.ref} is not a table of this model")
        if name in self._measures:
            raise ModelError(f"a measure named {self._measures[name].name!r} already exists")
        if name in home:
            raise ModelError(f"{home.ref} already has a column named {home[name].name!r}")

        node = coerce_any(expression)
        if node.kind == "modifier":
            raise DaxError(f"a measure can't be a CALCULATE modifier: {node.to_dax()}")
        for col in columns_in(node):
            if col.table.model is not self:
                raise ModelError(f"{col.ref} belongs to a different model")
        measure = Measure(self, name, node, home)
        if any(m is measure for m in measures_in(node)):
            raise DaxError(f"A circular dependency was detected: {measure.ref}")
        measure.set(
            description=description,
            display_name=display_name,
            format_string=format_string,
            display_folder=display_folder,
            is_hidden=is_hidden,
            data_category=data_category,
            annotations=dict(annotations or {}),
        )
        self._measures.add(name, measure)
        return measure

    @property
    def measures(self) -> list[Measure]:
        return list(self._measures)

    def __getitem__(self, name: str) -> Measure:
        """Look up a measure by name, ignoring case: ``model["Total Sales"]``."""
        return self._measures[name]

    def to_dax_query(
        self,
        table_expression: Any,
        order_by: Sequence[Any] = (),
    ) -> str:
        """The DAX query that :meth:`evaluate` runs, to paste into Power BI Desktop.

        Includes a ``DEFINE MEASURE`` for every measure the query uses, so it runs as is
        in DAX query view. ``order_by`` lists expressions, each optionally followed by
        ``ASC`` or ``DESC``.
        """
        node = coerce_any(table_expression)
        if node.kind != "table":
            raise TypeError("EVALUATE needs a table expression, such as SUMMARIZECOLUMNS(...)")
        lines: list[str] = []
        measures, columns = self._dependencies(node)
        if measures or columns:
            lines.append("DEFINE")
            lines += [f"    {c.definition()}" for c in columns]
            lines += [f"    {m.definition()}" for m in measures]
        lines += ["EVALUATE", f"    {node.to_dax()}"]
        if order_by:
            keys = _orders("ORDER BY", tuple(order_by))
            parts: list[str] = []
            for key in keys:
                if isinstance(key, Keyword):
                    parts[-1] += f" {key.name}"
                elif not isinstance(key, _Omitted):
                    parts.append(key.to_dax())
            lines += ["ORDER BY", "    " + ", ".join(parts)]
        return "\n".join(lines)

    # --- evaluation (Phases 3-7) ------------------------------------------------

    def evaluate(self, table_expression: Any) -> pl.DataFrame:
        """Evaluate a table expression, like DAX ``EVALUATE``, and return a DataFrame.

        Columns are named as Power BI names them: ``Product[Color]`` for a group-by
        column and ``[Total]`` for a named expression. Rows come in no particular order.
        Anything the engine can't yet reproduce exactly raises ``NotSupportedError``.
        """
        from ._evaluate import Evaluator

        node = coerce_any(table_expression)
        if node.kind != "table":
            raise TypeError(
                "EVALUATE needs a table expression, such as SUMMARIZECOLUMNS(...) or "
                'ROW("Total", total)'
            )
        for col in columns_in(node):
            if col.table.model is not self:
                raise ModelError(f"{col.ref} belongs to a different model")
        for m in measures_in(node):
            if m.model is not self:
                raise ModelError(f"{m.ref} belongs to a different model")
        return Evaluator(self).evaluate(node)

    def value(self, expression: Measure | str | Any, *filters: Any) -> Any:
        """One value, such as a card shows: ``model.value(total, Customer["Tier"] == "Gold")``.

        Runs ``EVALUATE ROW("Value", CALCULATE(<expression>, <filters>...))`` and
        returns its one value as a plain Python value. ``expression`` is a measure, a
        measure's name, a scalar expression, or DAX text (``"SUM(Sales[Amount])"``). A
        name that matches a measure means that measure; any other text is parsed as DAX.
        ``filters`` are CALCULATE filter arguments: True/False conditions, filter tables
        and modifiers such as ``ALL(Product)``, as expressions or DAX text.

        The filter context starts empty, as for a card with no slicers. BLANK comes back
        as None. As in :meth:`evaluate`'s frames, a Whole Number is an ``int``, a
        Decimal Number a ``float``, a Fixed Decimal Number a ``decimal.Decimal``, a
        Date/Time a ``datetime.datetime``, Text a ``str`` and True/False a ``bool``.
        """
        from ._functions import CALCULATE
        from ._special import ROW

        node = self._value_argument(expression, "expression")
        if getattr(node, "kind", None) == "table":
            raise TypeError(
                "value() needs a measure or a scalar expression, not a table; "
                "use evaluate() for a table"
            )
        args = [self._value_argument(f, "filter") for f in filters]
        if args:
            node = CALCULATE(node, *args)
        frame = self.evaluate(ROW("Value", node))
        return frame.item()

    def _value_argument(self, arg: Any, role: str) -> Any:
        """A value() argument as an expression: text is a measure name or DAX."""
        if not isinstance(arg, str):
            return arg
        if role == "expression":
            measure = self._measures.get(arg)
            if measure is not None:
                return measure
        return self.parse_dax(arg)

    def _dependencies(self, node: Any) -> tuple[list[Measure], list[Column]]:
        """Measures and calculated columns an expression uses, directly or not, in
        model order."""
        measures: dict[int, Measure] = {}
        columns: dict[int, Column] = {}

        def visit(n: Any) -> None:
            for sub in n.walk():
                if getattr(sub, "is_measure_ref", False) and id(sub) not in measures:
                    measures[id(sub)] = sub
                    visit(sub.expression)
                elif (
                    getattr(sub, "is_column_ref", False)
                    and sub.expression is not None
                    and id(sub) not in columns
                ):
                    columns[id(sub)] = sub
                    visit(sub.expression)

        visit(node)
        m_order = {id(m): i for i, m in enumerate(self._measures)}
        c_order = {id(c): i for i, c in enumerate(self._calculated)}
        return (
            sorted(measures.values(), key=lambda m: m_order.get(id(m), len(m_order))),
            sorted(columns.values(), key=lambda c: c_order.get(id(c), len(c_order))),
        )

    # --- calculated columns ------------------------------------------------------

    def add_column(
        self,
        table: Table | str,
        name: str,
        expression: Any,
        *,
        data_type: DaxType | str | None = None,
        description: str | None = None,
        display_name: str | None = None,
        format_string: str | None = None,
        display_folder: str | None = None,
        is_hidden: bool = False,
        data_category: str | None = None,
        summarize_by: str | None = None,
        annotations: dict[str, str] | None = None,
    ) -> Column:
        """Add a calculated column, evaluated in the row context of each row.

        As in Power BI, a measure or CALCULATE in the expression turns the current row
        into a filter (context transition)::

            model.add_column(Product, "Total Sales", total)    # per-product sales
            model.add_column(Sales, "Color", RELATED(Product["Color"]))

        Calculated columns are recomputed by :meth:`refresh`. ``data_type`` overrides
        the type worked out from the expression.
        """
        home = self._tables[table] if isinstance(table, str) else table
        if self._tables.get(home.name) is not home:
            raise ModelError(f"{home.ref} is not a table of this model")
        _check_name(name, "column")
        if name in home:
            raise ModelError(f"{home.ref} already has a column named {home[name].name!r}")
        for m in self._measures:
            if m.table is home and m.name.casefold() == name.casefold():
                raise ModelError(f"{home.ref} already has a measure named {m.name!r}")

        node = coerce_any(expression)
        if node.kind != "scalar":
            raise DaxError(f"a calculated column must return a single value, not {node.to_dax()}")
        for col in columns_in(node):
            if col.table.model is not self:
                raise ModelError(f"{col.ref} belongs to a different model")
        if _transitions(node) and self.row_identifier(home) is None:
            new_deps = self._transition_columns(node, home)
            for other in self._calculated:
                if not isinstance(other, Column) or other.table is not home:
                    continue
                other_deps = self._transition_columns(other.expression, home)
                if _depends(other_deps, name) and (
                    _depends(new_deps, other.name) or any(c is other for c in columns_in(node))
                ):
                    new_ref = f"{home.ref}[{name}]"
                    raise DaxError(
                        f"A circular dependency was detected: {new_ref}, {other.ref}, "
                        f"{new_ref}. (Both calculated columns use context transition on a "
                        "table with no unique key column. Mark one with is_key=True, or use "
                        "the table as the one side of a relationship.)"
                    )

        from ._evaluate import BLANK_TYPE, infer_type

        if data_type is not None:
            dax_type = DaxType(data_type)
        else:
            inferred = infer_type(node)
            dax_type = inferred if isinstance(inferred, DaxType) else None  # type: ignore[assignment]
        column = Column(home, name, dax_type or DaxType.STRING)
        column.expression = node
        values = self._column_values(column)
        if dax_type is None:
            from ._evaluate import _type_of

            if inferred == BLANK_TYPE and all(v is None for v in values):
                raise NotSupportedError("a calculated column that is always BLANK")
            dax_type = _type_of(values)
            column.data_type = dax_type
            column.summarize_by = "sum" if dax_type.is_numeric else "none"
        column.set(
            description=description,
            display_name=display_name,
            format_string=format_string,
            display_folder=display_folder,
            is_hidden=is_hidden,
            data_category=data_category,
            annotations=dict(annotations or {}),
        )
        if summarize_by is not None:
            column.summarize_by = summarize_by
        home._columns.add(name, column)
        home._data = home._data.with_columns(_series(column, values))
        self._calculated.append(column)
        for rel in self._relationships:
            rel._invalidate()
        return column

    def _transition_columns(self, node: Any, home: Table) -> set[str] | None:
        """The columns of ``home`` whose values a calculated column's context transitions
        depend on (folded to lower case), or None for all of them.

        Power BI leaves out a transition whose expression reads only tables that
        ``home`` can't filter, and a CALCULATE that keeps only some of ``home``'s
        columns with ALLEXCEPT (or none with ALL or REMOVEFILTERS). That is why several
        such columns on a table with no key don't always make a circular dependency.
        """
        reach = self._filtered_by(home)
        deps: set[str] = set()
        for point in _transition_points(node):
            inner = [point]
            if getattr(point, "is_measure_ref", False):
                inner += [m.expression for m in measures_in(point) if m.expression is not None]
                if point.expression is not None:
                    inner.append(point.expression)
            tables: list[Any] = []
            for sub in inner:
                for n in sub.walk():
                    if getattr(n, "name", None) in _MODIFIERS and hasattr(n, "args"):
                        return _ALL_COLUMNS
                    if isinstance(n, Table):
                        tables.append(n)
                    elif is_column(n):
                        tables.append(n.table)
            if getattr(point, "name", None) == "RELATEDTABLE":
                return _ALL_COLUMNS
            if not any(id(t) in reach for t in tables):
                continue  # nothing it reads can be filtered by home's row
            kept = _kept_columns(point, home)
            if kept is _ALL_COLUMNS:
                return _ALL_COLUMNS
            deps |= kept
        return deps

    def _filtered_by(self, home: Table) -> set[int]:
        """Tables a filter on ``home`` reaches through active relationships."""
        seen = {id(home)}
        frontier = [home]
        while frontier:
            table = frontier.pop()
            for rel in self._relationships:
                if not rel.is_active:
                    continue
                both = rel.cross_filter is CrossFilter.BOTH or (
                    rel.cardinality is Cardinality.ONE_TO_ONE
                )
                if rel.to_table is table:
                    nxt = rel.from_table
                elif rel.from_table is table and both:
                    nxt = rel.to_table
                else:
                    continue
                if id(nxt) not in seen:
                    seen.add(id(nxt))
                    frontier.append(nxt)
        return seen

    def row_identifier(self, table: Table) -> Column | None:
        """A column that identifies each row of ``table``: one marked ``is_key``, or the
        table's key in a relationship where it is the one side.

        Context transition in a calculated column filters only this column when there
        is one, which is why Power BI allows several such columns without a circular
        dependency.
        """
        for col in table.columns:
            if col.is_key and col.expression is None:
                return col
        for rel in self._relationships:
            if rel.to_table is table and rel.cardinality is not Cardinality.MANY_TO_MANY:
                return rel.to_column
        return None

    def _column_values(self, column: Column) -> list[Any]:
        from ._evaluate import Evaluator

        assert column.expression is not None
        return Evaluator(self, computing=column).column_values(column.table, column.expression)

    def _compute_column(self, column: Column) -> None:
        values = self._column_values(column)
        column.table._data = column.table._data.with_columns(_series(column, values))

    # --- DAX text -----------------------------------------------------------------

    def parse_dax(self, text: str, *, table: Table | str | None = None) -> Any:
        """Build an expression from DAX text, the same one the Python functions build.

        ``model.parse_dax("SUM(Sales[Amount])")`` equals ``SUM(Sales["Amount"])``. Pass
        ``table`` for a calculated column's formula, where ``[Price]`` means that
        table's column. Syntax the engine doesn't reproduce raises
        :class:`NotSupportedError`; invalid DAX raises :class:`DaxError`.
        """
        from ._parser import ModelResolver, parse

        home = self._tables[table] if isinstance(table, str) else table
        return parse(text, ModelResolver(self), home)

    def evaluate_dax(self, query: str) -> pl.DataFrame:
        """Run a DAX query, as in Power BI's DAX query view: ``DEFINE ... EVALUATE ...``.

        As in Power BI, ``DEFINE MEASURE`` and ``DEFINE COLUMN`` last only for the
        query (a query measure replaces a model measure of the same name), and may refer
        to each other in any order. One ``EVALUATE`` is supported, without ``ORDER BY``.
        """
        from ._parser import evaluate_query

        result: pl.DataFrame = evaluate_query(self, query)
        return result

    # --- metadata ---------------------------------------------------------------

    def describe(self) -> dict[str, pl.DataFrame]:
        """The model's metadata as tables: ``tables``, ``columns``, ``measures``, ``relationships``.

        Useful for documentation pages and for building report field pickers.
        """
        tables = pl.DataFrame(
            [
                {
                    "table": t.name,
                    "display_name": t.display_name,
                    "description": t.description,
                    "rows": len(t),
                    "is_hidden": t.is_hidden,
                    "is_date_table": t.is_date_table,
                    "source": t.source.describe(),
                }
                for t in self._tables
            ],
            schema={
                "table": pl.String, "display_name": pl.String, "description": pl.String,
                "rows": pl.Int64, "is_hidden": pl.Boolean, "is_date_table": pl.Boolean,
                "source": pl.String,
            },
        )  # fmt: skip
        columns = pl.DataFrame(
            [
                {
                    "table": c.table.name,
                    "column": c.name,
                    "display_name": c.display_name,
                    "description": c.description,
                    "data_type": c.data_type.value,
                    "format_string": c.format_string,
                    "display_folder": c.display_folder,
                    "is_hidden": c.is_hidden,
                    "data_category": c.data_category,
                    "summarize_by": c.summarize_by.value,
                    "sort_by_column": (
                        c.sort_by_column.name if c.sort_by_column is not None else None
                    ),
                }
                for t in self._tables
                for c in t.columns
            ],
            schema={
                "table": pl.String, "column": pl.String, "display_name": pl.String,
                "description": pl.String, "data_type": pl.String, "format_string": pl.String,
                "display_folder": pl.String, "is_hidden": pl.Boolean,
                "data_category": pl.String, "summarize_by": pl.String,
                "sort_by_column": pl.String,
            },
        )  # fmt: skip
        measures = pl.DataFrame(
            [
                {
                    "measure": m.name,
                    "table": m.table.name,
                    "display_name": m.display_name,
                    "description": m.description,
                    "format_string": m.format_string,
                    "display_folder": m.display_folder,
                    "is_hidden": m.is_hidden,
                }
                for m in self._measures
            ],
            schema={
                "measure": pl.String, "table": pl.String, "display_name": pl.String,
                "description": pl.String, "format_string": pl.String,
                "display_folder": pl.String, "is_hidden": pl.Boolean,
            },
        )  # fmt: skip
        relationships = pl.DataFrame(
            [
                {
                    "name": r.name,
                    "from": r.from_column.ref,
                    "to": r.to_column.ref,
                    "cardinality": r.cardinality.value,
                    "cross_filter": r.cross_filter.value,
                    "is_active": r.is_active,
                    "description": r.description,
                    "unmatched_rows": r.unmatched_rows,
                }
                for r in self._relationships
            ],
            schema={
                "name": pl.String, "from": pl.String, "to": pl.String,
                "cardinality": pl.String, "cross_filter": pl.String, "is_active": pl.Boolean,
                "description": pl.String, "unmatched_rows": pl.Int64,
            },
        )  # fmt: skip
        return {
            "tables": tables,
            "columns": columns,
            "measures": measures,
            "relationships": relationships,
        }

    def __repr__(self) -> str:
        return (
            f"Model({len(self._tables)} tables, {len(self._relationships)} relationships, "
            f"{len(self._measures)} measures)"
        )


class _CalculatedTable(Source):
    calculated = True  # its text is kept as computed (not trimmed like loaded data)
    """The source of a calculated table: its expression, evaluated on the model."""

    def __init__(self, model: Model, expression: Any, renames: dict[str, str]) -> None:
        self.model = model
        self.expression = expression
        self.renames = renames
        self.frame: pl.DataFrame | None = None

    def load(self) -> pl.DataFrame:
        if self.frame is not None:
            frame, self.frame = self.frame, None
            return frame
        result = self.model.evaluate(self.expression)
        names: dict[str, str] = {}
        wanted = {_normal_label(k): v for k, v in self.renames.items()}
        seen: set[str] = set()
        for label in result.columns:
            name = wanted.get(_normal_label(label)) or _label_name(label)
            if name.casefold() in seen:
                raise NotSupportedError(f"a calculated table with two columns named {name!r}")
            seen.add(name.casefold())
            names[label] = name
        return result.rename(names)

    def describe(self) -> str:
        return f"calculated table: {self.expression.to_dax()}"


_LABEL = re.compile(r"\[((?:[^\]]|\]\])*)\]$")


def _label_name(label: str) -> str:
    """The column name in a result label: ``Color`` from ``Product[Color]``."""
    m = _LABEL.search(label)
    return m.group(1).replace("]]", "]") if m else label


def _normal_label(label: str) -> str:
    """A result label compared without quotes or case: ``'Sales'[X]`` is ``sales[x]``."""
    label = label.strip()
    m = _LABEL.search(label)
    if not m:
        return label.casefold()
    table = label[: m.start()].strip()
    if table.startswith("'") and table.endswith("'"):
        table = table[1:-1].replace("''", "'")
    return f"{table}[{m.group(1)}]".casefold()


def _storage_type(dtype: pl.DataType) -> DaxType:
    """The DAX type of a result column, from the dtype the engine stores it in."""
    for dax_type in DaxType:
        if dax_type.polars_dtype == dtype:
            return dax_type
    from .types import infer_dax_type

    return infer_dax_type(dtype)


_ALL_COLUMNS = None  # a context transition that filters every column of the table
_MODIFIERS = ("USERELATIONSHIP", "CROSSFILTER", "TREATAS")


def _depends(deps: set[str] | None, name: str) -> bool:
    return deps is None or name.casefold() in deps


def _transitions(node: Any) -> bool:
    """Whether a calculated column's expression does context transition."""
    for n in node.walk():
        if getattr(n, "is_measure_ref", False):
            return True
        if getattr(n, "name", None) in ("CALCULATE", "CALCULATETABLE", "RELATEDTABLE") and hasattr(
            n, "args"
        ):
            return True
    return False


def _series(column: Column, values: list[Any]) -> pl.Series:
    from ._evaluate import convert

    values = [convert(v, column.data_type) for v in values]
    try:
        series = pl.Series(column.name, values, dtype=column.data_type.polars_dtype, strict=True)
    except (TypeError, pl.exceptions.PolarsError):
        raise DaxError(
            f"the values of {column.ref} don't fit its data type {column.data_type.value}"
        ) from None
    if column.table._row_order_known:
        # Power BI stores one spelling for computed text that differs only by case:
        # the first in row order (trailing spaces are kept, so "q " and "Q" differ).
        series = case_first_spellings(series)
    return series


def _check_name(name: str, kind: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ModelError(f"a {kind} name can't be empty")
    if name != name.strip():
        raise ModelError(f"a {kind} name can't start or end with spaces: {name!r}")


def _check_keys(rel: Relationship) -> None:
    to_dupes = duplicate_count(rel.to_column)
    if to_dupes:
        raise ModelError(
            f"{rel.to_column.ref} has duplicate values, so it can't be the one side of a "
            "relationship. Both columns have duplicates: many-to-many relationships are "
            "not supported yet"
            if duplicate_count(rel.from_column)
            else f"{rel.to_column.ref} has duplicate values, so it can't be the one side of a "
            "relationship"
        )
    if rel.cardinality is Cardinality.ONE_TO_ONE and duplicate_count(rel.from_column):
        raise ModelError(
            f"{rel.from_column.ref} has duplicate values, so the relationship can't be one-to-one"
        )


def _transition_points(node: Any) -> list[Any]:
    """The measure references and CALCULATE-like calls in an expression."""
    calls = ("CALCULATE", "CALCULATETABLE", "RELATEDTABLE")
    return [
        n
        for n in node.walk()
        if getattr(n, "is_measure_ref", False)
        or (getattr(n, "name", None) in calls and hasattr(n, "args"))
    ]


def _kept_columns(point: Any, home: Table) -> set[str] | None:
    """The columns of ``home`` a transition still filters after the CALCULATE's own
    ALL, ALLEXCEPT or REMOVEFILTERS of the whole table; None for all of them."""
    if getattr(point, "is_measure_ref", False) or not hasattr(point, "args"):
        return _ALL_COLUMNS
    for arg in point.args[1:]:
        fn = getattr(arg, "name", None)
        args = getattr(arg, "args", None)
        if not args or args[0] is not home:
            continue
        if fn in ("ALL", "REMOVEFILTERS") and len(args) == 1:
            return set()
        if fn == "ALLEXCEPT" and all(is_column(a) and a.table is home for a in args[1:]):
            return {a.name.casefold() for a in args[1:]}
    return _ALL_COLUMNS
