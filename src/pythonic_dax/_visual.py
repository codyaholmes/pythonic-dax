"""Visual calculations: DAX calculations on a visual's result grid (Phase 12).

In Power BI a visual calculation is a column added to a visual's own data, not to the
model. It runs after the visual's query, on the grid the query returned, and never
touches filter context. :func:`visual_calc` does the same on a frame from
:meth:`Model.evaluate`: it takes the grid and gives it back with one column per
calculation.

The grid's rows axis is a hierarchy of group-by columns (``Region``, ``Year``,
``Month``). When the query used ``ROLLUPADDISSUBTOTAL``, the grid also holds a subtotal
row for each parent and a grand total row, and each row belongs to one *level*: the
grand total is level 0, a Region subtotal level 1 and so on, down to the detail rows.
The rules below were measured in Power BI Desktop with ``WITH VISUAL SHAPE`` queries:

- **Levels are separate.** RUNNINGSUM, MOVINGAVERAGE, PREVIOUS, NEXT, FIRST and LAST
  work along the rows of the current row's own level; a Year subtotal row only ever
  sees other Year subtotal rows.
- **Order.** Each level is sorted on its own by the axis's ORDER BY (``order_by``;
  by default the group-by columns, ascending). Ties are broken by the group-by columns
  in hierarchy order, ascending. A sort on a value column is therefore flat within a
  level, not nested under parents.
- **Blanks.** By default a BLANK number sorts as zero (between negative and positive
  numbers) and BLANK text before all other text. The ``blanks`` argument ``FIRST`` or
  ``LAST`` puts BLANK first or last whatever the direction, tie-breaking columns
  included.
- **Reset.** ``NONE`` (or 0) runs along the whole level. A positive N restarts for
  each value of the first N group-by columns (``HIGHESTPARENT`` is 1); a negative N
  restarts for each value of all but the last ``-N`` columns grouped at that level
  (``LOWESTPARENT`` is -1). At a level with fewer columns, only those count.
- **COLLAPSE** evaluates its expression on the row N levels up (by default the
  parent); at the top level it gives the row's own value. COLLAPSEALL goes to the
  grand total. Without subtotal rows the detail level is the top level.
- **BLANK values.** RUNNINGSUM skips BLANK and is BLANK until the first number;
  MOVINGAVERAGE averages the numbers in its window and is BLANK when there are none;
  PREVIOUS, NEXT, FIRST and LAST return the value they land on, BLANK included.

Anything else (the COLUMNS axis, a grid with subtotals for only some levels, aggregate
functions inside a calculation, ...) raises :class:`NotSupportedError`.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import Any

import polars as pl

from . import _scalar as sc
from .errors import DaxError, NotSupportedError
from .expr import (
    BinaryOp,
    Call,
    ColumnName,
    Expr,
    Keyword,
    Literal_,
    UnaryOp,
    VarBlock,
    VarRef,
    _Omitted,
    coerce,
    is_column,
    is_measure,
)

__all__ = [
    "COLLAPSE",
    "COLLAPSEALL",
    "MOVINGAVERAGE",
    "NEXT",
    "PREVIOUS",
    "RUNNINGSUM",
    "visual_calc",
]

AXES = ("ROWS", "COLUMNS")
BLANKS = ("DEFAULT", "FIRST", "LAST")
RESETS = {"NONE": 0, "HIGHESTPARENT": 1, "LOWESTPARENT": -1}

VISUAL_FUNCTIONS = frozenset(
    {"RUNNINGSUM", "MOVINGAVERAGE", "PREVIOUS", "NEXT", "FIRST", "LAST", "COLLAPSE",
     "COLLAPSEALL"}
)  # fmt: skip

# Scalar functions that only read the values they are given, so they work the same on
# one row of a visual's grid as anywhere else. Aggregations, iterators and anything
# that reads filter context are left out: in a visual calculation they mean something
# else, which this library doesn't reproduce yet.
_ROW_FUNCTIONS = frozenset(
    {
        "IF", "AND", "OR", "NOT", "BLANK", "TRUE", "FALSE", "DIVIDE", "SWITCH",
        "COALESCE", "IFERROR", "ISBLANK", "ISERROR", "ISNUMBER", "ISTEXT", "ISLOGICAL",
        "ABS", "ROUND", "ROUNDUP", "ROUNDDOWN", "INT", "TRUNC", "MOD", "POWER", "SQRT",
        "EXP", "LN", "LOG", "LOG10", "SIGN", "CEILING", "FLOOR", "MROUND", "QUOTIENT",
        "CONCATENATE", "LEFT", "RIGHT", "MID", "LEN", "UPPER", "LOWER", "TRIM",
        "SUBSTITUTE", "REPLACE", "SEARCH", "FIND", "REPT", "EXACT", "CONTAINSSTRING",
        "CONTAINSSTRINGEXACT", "FORMAT", "VALUE", "FIXED", "CONVERT", "CURRENCY", "DATE",
        "TIME", "DATEVALUE", "TIMEVALUE", "YEAR", "MONTH", "DAY", "HOUR", "MINUTE",
        "SECOND", "WEEKDAY", "WEEKNUM", "QUARTER", "EDATE", "EOMONTH", "DATEDIFF",
    }
)  # fmt: skip


# --- building the expressions ----------------------------------------------------------


def _column_arg(function: str, value: Any) -> Expr:
    """The first argument of most visual functions: a column of the visual."""
    if isinstance(value, ColumnName) or is_column(value):
        return value  # type: ignore[no-any-return]
    raise DaxError(f"Function {function} expects a column reference as argument number 1.")


def _int(value: Any) -> int | None:
    if isinstance(value, Literal_):
        value = value.value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _bool(value: Any) -> bool | None:
    if isinstance(value, Literal_):
        value = value.value
    if isinstance(value, bool):
        return value
    if isinstance(value, Call) and value.name in ("TRUE", "FALSE") and not value.args:
        return value.name == "TRUE"
    return None


def _options(function: str, options: Sequence[Any], *, reset: bool = True) -> dict[str, Any]:
    """Read the optional axis, blanks and reset arguments, in that order.

    As in DAX, any of them can be left out: ``RUNNINGSUM([Sales], HIGHESTPARENT)`` and
    ``RUNNINGSUM([Sales], ROWS, LAST, 1)`` both work. Returns the values found, with
    ``reset`` as a number.
    """
    found: dict[str, Any] = {"axis": "ROWS", "blanks": "DEFAULT", "reset": 0}
    stage = 0
    for value in options:
        if isinstance(value, _Omitted):
            stage += 1
            continue
        name = value.name if isinstance(value, Keyword) else None
        number = _int(value)
        if name in AXES and stage < 1:
            found["axis"], stage = name, 1
        elif name in BLANKS and stage < 2:
            found["blanks"], stage = name, 2
        elif reset and name in RESETS and stage < 3:
            found["reset"], stage = RESETS[name], 3
        elif reset and number is not None and stage < 3:
            found["reset"], stage = number, 3
        else:
            shown = value.to_dax() if isinstance(value, Expr) else repr(value)
            raise DaxError(f"{function}: unexpected argument {shown}")
    return found


def _arg(value: Any) -> Any:
    """An argument as the call node keeps it: keywords stay keywords."""
    if isinstance(value, Keyword | _Omitted):
        return value
    return coerce(value)


def _call(function: str, first: Any, *rest: Any) -> Expr:
    return Call(function, [first, *(_arg(v) for v in rest)])


def RUNNINGSUM(column: Any, *axis_blanks_reset: Any) -> Expr:
    """RUNNINGSUM(<column>[, <axis>][, <blanks>][, <reset>])

    A visual calculation: the running total of ``column`` along the axis, in the
    visual's sort order. Use it in :func:`visual_calc`.
    """
    column = _column_arg("RUNNINGSUM", column)
    _options("RUNNINGSUM", axis_blanks_reset)
    return _call("RUNNINGSUM", column, *axis_blanks_reset)


def MOVINGAVERAGE(column: Any, windowSize: Any, *includeCurrent_axis_blanks_reset: Any) -> Expr:
    """MOVINGAVERAGE(<column>, <windowSize>[, <includeCurrent>][, <axis>][, <blanks>][, <reset>])

    A visual calculation: the average of ``column`` over the last ``windowSize`` rows
    of the axis (the current row included unless ``includeCurrent`` is FALSE). Use it
    in :func:`visual_calc`.
    """
    column = _column_arg("MOVINGAVERAGE", column)
    if _int(windowSize) is None:
        raise DaxError("MOVINGAVERAGE: windowSize must be a whole number")
    _moving_options(includeCurrent_axis_blanks_reset)
    return _call("MOVINGAVERAGE", column, windowSize, *includeCurrent_axis_blanks_reset)


def _moving_options(options: Sequence[Any]) -> tuple[bool, dict[str, Any]]:
    include = True
    if options and _bool(options[0]) is not None:
        include = bool(_bool(options[0]))
        options = options[1:]
    return include, _options("MOVINGAVERAGE", options)


def PREVIOUS(column: Any, *steps_axis_blanks_reset: Any) -> Expr:
    """PREVIOUS(<column>[, <steps>][, <axis>][, <blanks>][, <reset>])

    A visual calculation: the value of ``column`` ``steps`` rows back along the axis
    (1 by default), or BLANK before the first row. Use it in :func:`visual_calc`.
    """
    return _shift("PREVIOUS", column, steps_axis_blanks_reset)


def NEXT(column: Any, *steps_axis_blanks_reset: Any) -> Expr:
    """NEXT(<column>[, <steps>][, <axis>][, <blanks>][, <reset>])

    A visual calculation: the value of ``column`` ``steps`` rows on along the axis
    (1 by default), or BLANK after the last row. Use it in :func:`visual_calc`.
    """
    return _shift("NEXT", column, steps_axis_blanks_reset)


def _shift(function: str, column: Any, options: Sequence[Any]) -> Expr:
    column = _column_arg(function, column)
    _shift_options(function, options)
    return _call(function, column, *options)


def _shift_options(function: str, options: Sequence[Any]) -> tuple[int, dict[str, Any]]:
    steps = 1
    if options and _int(options[0]) is not None:
        steps = _int(options[0]) or 0
        options = options[1:]
        if steps < 1:
            raise DaxError(f"{function}'s Steps argument must be greater than or equal to 1.")
    return steps, _options(function, options)


def _first_last(function: str) -> Callable[..., Expr]:
    def build(column: Any, *axis_blanks_reset: Any) -> Expr:
        column = _column_arg(function, column)
        _options(function, axis_blanks_reset)
        return _call(function, column, *axis_blanks_reset)

    return build


def COLLAPSE(expression: Any, *axis_n: Any) -> Expr:
    """COLLAPSE(<expression>[, <axis>][, <N>])

    A visual calculation: ``expression`` evaluated on the row N levels up the axis's
    hierarchy (1 by default, the parent). ``DIVIDE([Sales], COLLAPSE([Sales], ROWS))``
    is the percent of parent. Use it in :func:`visual_calc`.
    """
    _collapse_options("COLLAPSE", axis_n)
    return _call("COLLAPSE", coerce(expression), *axis_n)


def COLLAPSEALL(expression: Any, *axis: Any) -> Expr:
    """COLLAPSEALL(<expression>[, <axis>])

    A visual calculation: ``expression`` evaluated on the axis's grand total row. Use
    it in :func:`visual_calc`.
    """
    _collapse_options("COLLAPSEALL", axis, levels=False)
    return _call("COLLAPSEALL", coerce(expression), *axis)


def _collapse_options(
    function: str, options: Sequence[Any], *, levels: bool = True
) -> tuple[str, int]:
    axis, n = "ROWS", 1
    rest = list(options)
    if rest and isinstance(rest[0], Keyword) and rest[0].name in AXES:
        axis = rest.pop(0).name
    elif rest and isinstance(rest[0], _Omitted):
        rest.pop(0)
    if levels and rest and _int(rest[0]) is not None:
        n = _int(rest.pop(0)) or 0
        if n < 1:
            raise NotSupportedError(f"{function} with N less than 1")
    if rest:
        raise DaxError(f"{function}: unexpected argument {rest[0]!r}")
    return axis, n


class KeywordFunction(Keyword):
    """A DAX word that is both a keyword and a function, as FIRST and LAST are.

    ``FIRST`` alone is the keyword (``ORDERBY(..., FIRST)``); ``FIRST([Sales])`` is the
    visual calculation."""

    __slots__ = ("_build",)

    def __init__(self, name: str, build: Callable[..., Expr]) -> None:
        super().__init__(name)
        self._build = build

    def __call__(self, *args: Any) -> Expr:
        return self._build(*args)


FIRST = KeywordFunction("FIRST", _first_last("FIRST"))
"""FIRST(<column>[, <axis>][, <blanks>][, <reset>]): the value of ``column`` on the first
row of the axis (a visual calculation). Alone, ``FIRST`` is the blanks keyword."""

LAST = KeywordFunction("LAST", _first_last("LAST"))
"""LAST(<column>[, <axis>][, <blanks>][, <reset>]): the value of ``column`` on the last
row of the axis (a visual calculation). Alone, ``LAST`` is the blanks keyword."""


def _refuse(name: str) -> Callable[..., Any]:
    def handler(_ev: Any, _args: Any, _ctx: Any) -> Any:
        raise DaxError(
            f"{name} is a visual calculation function: it only works on a visual's grid. "
            "Use pythonic_dax.visual_calc() on the query's result."
        )

    return handler


SCALAR = {name: _refuse(name) for name in VISUAL_FUNCTIONS}
"""Handlers for the model's engine: these functions are refused outside visual_calc,
as Power BI refuses them in measures."""


# --- the visual's grid -----------------------------------------------------------------

_HEADER = re.compile(r"^(?:'?[^'\[]*'?)?\[(?P<name>.+)\]$")


def _visual_name(header: str) -> str:
    """``Region[Region]`` and ``[Sales]`` are the visual's ``[Region]`` and ``[Sales]``."""
    m = _HEADER.match(header)
    return m["name"].replace("]]", "]") if m else header


def _header_of_column(column: Any) -> str:
    return f"{column.table.name}[{column.name}]"


class _Columns:
    """The visual's columns, for a calculation written as a Python function:
    ``lambda v: RUNNINGSUM(v["Sales"])``."""

    def __init__(self, names: Mapping[str, str | None]) -> None:
        self._names = names

    def __getitem__(self, name: str) -> ColumnName:
        if name not in self._names:
            known = ", ".join(sorted(self._names))
            raise KeyError(f"the visual has no column named {name!r} (it has {known})")
        return ColumnName(name)

    def __getattr__(self, name: str) -> ColumnName:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(str(exc)) from None


class _NoModel:
    """Resolves nothing: in a visual calculation, ``[Name]`` is a column of the visual."""

    def table(self, name: str) -> None:
        return None

    def column(self, table: Any, name: str) -> None:
        return None

    def measure(self, name: str) -> None:
        return None


class _Grid:
    """The rows axis of a visual's grid: its levels, sort orders and partitions."""

    def __init__(
        self,
        frame: pl.DataFrame,
        rows: Sequence[Any],
        order_by: Sequence[Any],
    ) -> None:
        if not rows:
            raise TypeError("visual_calc needs the rows axis: rows=[<group-by column>, ...]")
        self.frame = frame
        self.height = frame.height
        self.groups: list[str] = []
        flags: list[str | None] = []
        for item in rows:
            column, flag = item if isinstance(item, tuple) else (item, None)
            self.groups.append(self._header(column, "rows"))
            flags.append(None if flag is None else self._flag(flag))
        self.n = len(self.groups)
        if len(set(self.groups)) < self.n:
            raise ValueError("a column is listed twice in rows")
        given = [f for f in flags if f is not None]
        if given and len(given) < self.n:
            raise NotSupportedError(
                "a visual with subtotals for only some levels of its rows (give a total "
                "column for every level, or none)"
            )
        self.totals = bool(given)
        self.level = self._levels([f for f in flags if f is not None])
        self.values = {h: frame[h].to_list() for h in frame.columns}
        self.order = self._order_by(order_by)
        self._sorted: dict[tuple[int, str], list[int]] = {}
        self._by_level: dict[int, list[int]] = {}
        for i, d in enumerate(self.level):
            self._by_level.setdefault(d, []).append(i)
        for d, members in self._by_level.items():
            keys = {self.key(i, d) for i in members}
            if len(keys) < len(members):
                raise ValueError(
                    "the grid has two rows for the same group; pass the total columns "
                    "of ROLLUPADDISSUBTOTAL in rows=[(column, total_column), ...]"
                )

    # --- reading the arguments ---

    def _header(self, value: Any, role: str) -> str:
        if is_column(value):
            header = _header_of_column(value)
        elif isinstance(value, ColumnName):
            header = self._by_name(value.name)
        elif isinstance(value, str):
            header = value if value in self.frame.columns else self._by_name(value)
        else:
            raise TypeError(f"visual_calc {role}: expected a column, got {value!r}")
        if header not in self.frame.columns:
            raise ValueError(f"visual_calc {role}: the grid has no column {header}")
        return header

    def _by_name(self, name: str) -> str:
        bare = _visual_name(name) if name.endswith("]") else name
        matches = [h for h in self.frame.columns if _visual_name(h) == bare]
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise ValueError(f"the grid has no column named [{bare}]")
        raise ValueError(f"[{bare}] could mean any of {', '.join(matches)}")

    def _flag(self, value: Any) -> str:
        header = self._header(value, "total column")
        if self.frame[header].dtype != pl.Boolean:
            raise ValueError(f"the total column {header} must be True/False")
        return header

    def _levels(self, flags: list[str]) -> list[int]:
        if not flags:
            last = self.frame[self.groups[-1]]
            for header in self.frame.columns:
                column = self.frame[header]
                if column.dtype == pl.Boolean and (column & last.is_null()).any():
                    raise ValueError(
                        f"the grid looks like it has subtotal rows ({header}); pass the "
                        "total columns of ROLLUPADDISSUBTOTAL in rows=[(column, "
                        "total_column), ...]"
                    )
            return [self.n] * self.height
        levels = []
        for i in range(self.height):
            marks = [bool(self.frame[f][i]) for f in flags]
            depth = marks.index(True) if True in marks else self.n
            if any(not m for m in marks[depth:]):
                raise ValueError(
                    "the total columns don't follow the rows order: a level can only "
                    "be rolled up when every level under it is"
                )
            levels.append(depth)
        return levels

    def _order_by(self, items: Sequence[Any]) -> list[tuple[str, bool]]:
        order: list[tuple[str, bool]] = []
        for item in items:
            if isinstance(item, Keyword):
                if not order or item.name not in ("ASC", "DESC"):
                    raise ValueError(f"order_by: unexpected {item.name}")
                order[-1] = (order[-1][0], item.name == "DESC")
                continue
            order.append((self._header(item, "order_by"), False))
        return order

    # --- levels, keys and sorting ---

    def key(self, row: int, depth: int) -> tuple[Any, ...]:
        """The group-by values that identify a row at its level."""
        return tuple(self.values[h][row] for h in self.groups[:depth])

    def sorted_rows(self, depth: int, blanks: str) -> list[int]:
        cached = self._sorted.get((depth, blanks))
        if cached is not None:
            return cached
        rows = list(self._by_level.get(depth, []))
        keys = [(h, desc) for h, desc in self.order]
        keys += [(h, False) for h in self.groups[:depth]]
        descending = [desc for _, desc in keys]
        values = {r: [self.values[h][r] for h, _ in keys] for r in rows}
        if blanks == "DEFAULT":
            _check_blanks([values[r] for r in rows], len(keys))
        compare = _compare(descending, blanks)

        def cmp(a: int, b: int) -> int:
            result = compare(values[a], values[b])
            if result == 0 and a != b:
                raise NotSupportedError(
                    "a visual whose rows sort the same (text differing only in case)"
                )
            return result

        rows.sort(key=functools.cmp_to_key(cmp))
        self._sorted[(depth, blanks)] = rows
        return rows

    def partitions(self, depth: int, blanks: str, reset: int) -> list[list[int]]:
        """The rows of one level in order, split where the reset says to restart."""
        if abs(reset) > self.n:
            raise NotSupportedError(f"a reset of {reset} on an axis with {self.n} levels")
        if reset > 0:
            width = min(reset, depth)
        elif reset < 0:
            width = max(depth + reset, 0)
        else:
            width = 0
        rows = self.sorted_rows(depth, blanks)
        parts: dict[tuple[Any, ...], list[int]] = {}
        for r in rows:
            parts.setdefault(self.key(r, width), []).append(r)
        return list(parts.values())

    def each_partition(self, blanks: str, reset: int) -> list[list[int]]:
        return [part for depth in self._by_level for part in self.partitions(depth, blanks, reset)]

    def ancestor(self, row: int, levels_up: int | None) -> int:
        """The row ``levels_up`` levels above ``row`` (None: the top level)."""
        top = 0 if self.totals else self.n
        depth = self.level[row]
        target = top if levels_up is None else max(depth - levels_up, top)
        key = self.key(row, target)
        for r in self._by_level.get(target, []):
            if self.key(r, target) == key:
                return r
        raise NotSupportedError(
            "COLLAPSE to a subtotal row that isn't in the grid (every measure was BLANK there)"
        )


def _check_blanks(keys: list[list[Any]], width: int) -> None:
    """BLANK sorts as zero among numbers and first among text; next to a real zero,
    empty text or True/False, Power BI's order hasn't been checked."""
    for j in range(width):
        column = [k[j] for k in keys]
        if None not in column:
            continue
        for v in column:
            if isinstance(v, bool):
                raise NotSupportedError("a visual sorted on True/False values with BLANK")
            if (isinstance(v, int | float | Decimal) and v == 0) or v == "":
                raise NotSupportedError(
                    "a visual sorted on BLANK next to zero or empty text "
                    "(pass blanks FIRST or LAST to the function)"
                )


def _compare(descending: list[bool], blanks: str) -> Callable[[list[Any], list[Any]], int]:
    def cmp(a: list[Any], b: list[Any]) -> int:
        for x, y, desc in zip(a, b, descending, strict=True):
            if x is None and y is None:
                continue
            if x is None or y is None:
                if blanks == "FIRST":
                    return -1 if x is None else 1
                if blanks == "LAST":
                    return 1 if x is None else -1
                other = y if x is None else x
                if isinstance(other, int | float | Decimal):
                    x = 0 if x is None else x  # a BLANK number sorts as zero
                    y = 0 if y is None else y
                else:
                    order = -1 if x is None else 1  # BLANK first among text and dates
                    return -order if desc else order
            if sc.compare("<", x, y):
                return 1 if desc else -1
            if sc.compare(">", x, y):
                return -1 if desc else 1
        return 0

    return cmp


# --- evaluating the calculations ---------------------------------------------------------


class _Calculator:
    def __init__(self, grid: _Grid) -> None:
        self.grid = grid
        self.columns: dict[str, pl.Series] = {}  # visual name -> values
        self.ambiguous: set[str] = set()
        for header in grid.frame.columns:
            name = _visual_name(header)
            if name in self.columns:
                self.ambiguous.add(name)
            self.columns[name] = grid.frame[header]

    def add(self, name: str, values: pl.Series) -> None:
        self.columns[name] = values

    def column(self, node: Any) -> pl.Series:
        if is_column(node):
            header = _header_of_column(node)
            if header not in self.grid.frame.columns:
                raise DaxError(f"the visual has no column {header}")
            return self.grid.frame[header]
        name = node.name
        if name in self.ambiguous:
            raise DaxError(f"[{name}] is ambiguous: the visual has two columns with that name")
        if name not in self.columns:
            raise DaxError(
                f"Column '{name}' cannot be found or may not be used in this expression."
            )
        return self.columns[name]

    def values(self, node: Any) -> pl.Series:
        """The node's value on every row of the grid."""
        if isinstance(node, ColumnName) or is_column(node):
            return self.column(node)
        if isinstance(node, VarRef):
            return self.values(node.value)
        if isinstance(node, Call) and node.name in VISUAL_FUNCTIONS:
            return self.visual(node)
        return self.scalar(node)

    # --- the visual functions ---

    def visual(self, node: Call) -> pl.Series:
        name, args = node.name, list(node.args)
        if name in ("COLLAPSE", "COLLAPSEALL"):
            axis, n = _collapse_options(name, args[1:], levels=name == "COLLAPSE")
            _check_axis(axis)
            source = self.values(args[0])
            up = n if name == "COLLAPSE" else None
            parents: list[int | None] = [self.grid.ancestor(r, up) for r in range(self.grid.height)]
            return _take(source, parents)
        source = self.column(args[0])
        if name == "MOVINGAVERAGE":
            size = _int(args[1])
            if size is None or size < 1:
                raise NotSupportedError("MOVINGAVERAGE with a windowSize less than 1")
            include, opts = _moving_options(args[2:])
            _check_axis(opts["axis"])
            parts = self.grid.each_partition(opts["blanks"], opts["reset"])
            return _moving_average(source, parts, size, include, self.grid.height)
        if name in ("PREVIOUS", "NEXT"):
            steps, opts = _shift_options(name, args[1:])
        else:
            steps, opts = 0, _options(name, args[1:])
        _check_axis(opts["axis"])
        parts = self.grid.each_partition(opts["blanks"], opts["reset"])
        if name == "RUNNINGSUM":
            return _running_sum(source, parts, self.grid.height)
        picks: list[int | None] = [None] * self.grid.height
        for part in parts:
            for i, r in enumerate(part):
                if name == "PREVIOUS":
                    j = i - steps
                elif name == "NEXT":
                    j = i + steps
                elif name == "FIRST":
                    j = 0
                else:
                    j = len(part) - 1
                picks[r] = part[j] if 0 <= j < len(part) else None
        return _take(source, picks)

    # --- everything else, row by row, by the model's own engine ---

    def scalar(self, node: Any) -> pl.Series:
        from ._special import SELECTCOLUMNS
        from .model import Model

        data: dict[str, pl.Series] = {}
        memo: dict[int, Any] = {}
        model = Model()
        types: dict[str, dict[str, Any]] = {}

        def stash(values: pl.Series) -> str:
            key = f"c{len(data)}"
            data[key] = values.alias(key)
            if isinstance(values.dtype, pl.Decimal):
                types[key] = {"data_type": "currency"}
            return key

        # Two passes: the first collects the columns the table needs, the second
        # rebuilds the expression on that table.
        refs: dict[int, str] = {}

        def collect(n: Any) -> None:
            if isinstance(n, ColumnName) or is_column(n):
                refs[id(n)] = stash(self.column(n))
                return
            if isinstance(n, Call) and n.name in VISUAL_FUNCTIONS:
                refs[id(n)] = stash(self.visual(n))
                return
            _check_row_node(n)
            for child in _children(n):
                collect(child)

        collect(node)
        row = pl.Series("__row", range(self.grid.height), dtype=pl.Int64)
        table = model.add_table(
            "Visual",
            pl.DataFrame([row, *data.values()]) if data else pl.DataFrame([row]),
            columns=types or None,
        )

        def rebuild(n: Any) -> Any:
            if id(n) in refs:
                return table[refs[id(n)]]
            if id(n) in memo:
                return memo[id(n)]
            new = _rebuild(n, rebuild)
            memo[id(n)] = new
            return new

        expression = rebuild(node)
        result = model.evaluate(
            SELECTCOLUMNS(table, "__row", table["__row"], "__value", expression)
        )
        return result.sort("[__row]")["[__value]"]


def _check_axis(axis: str) -> None:
    if axis != "ROWS":
        raise NotSupportedError("visual calculations along the COLUMNS axis")


def _children(node: Any) -> list[Any]:
    if isinstance(node, VarBlock):
        return [*(v for _, v in node.variables), node.body]
    if isinstance(node, VarRef):
        return []
    if isinstance(node, Call):
        return [a for a in node.args if not isinstance(a, Keyword | _Omitted)]
    if isinstance(node, BinaryOp):
        return [node.left, node.right]
    if isinstance(node, UnaryOp):
        return [node.operand]
    return []


def _check_row_node(node: Any) -> None:
    if isinstance(node, Literal_ | BinaryOp | UnaryOp | VarBlock | VarRef):
        if isinstance(node, BinaryOp) and node.op == "IN":
            raise NotSupportedError("IN in a visual calculation")
        return
    if isinstance(node, Call):
        if node.name in ("MIN", "MAX") and len(node.args) == 2:
            return
        if node.name in _ROW_FUNCTIONS:
            return
        raise NotSupportedError(f"{node.name} in a visual calculation")
    if is_measure(node):
        raise DaxError(
            f"{node.ref} is a model measure; a visual calculation can only use the "
            "visual's columns, such as [Sales]"
        )
    kind = getattr(node, "kind", None)
    if kind in ("table", "modifier"):
        raise NotSupportedError("a table expression in a visual calculation")
    raise NotSupportedError(f"{type(node).__name__} in a visual calculation")


def _rebuild(node: Any, rebuild: Callable[[Any], Any]) -> Any:
    if isinstance(node, VarBlock):
        variables = [(name, rebuild(value)) for name, value in node.variables]
        return VarBlock(variables, rebuild(node.body))
    if isinstance(node, VarRef):
        return VarRef(node.name, rebuild(node.value))
    if isinstance(node, Call):
        args = [a if isinstance(a, Keyword | _Omitted) else rebuild(a) for a in node.args]
        return Call(node.name, args, node.dax_type)
    if isinstance(node, BinaryOp):
        return BinaryOp(node.op, rebuild(node.left), rebuild(node.right))
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, rebuild(node.operand))
    return node


def _take(source: pl.Series, picks: Sequence[int | None]) -> pl.Series:
    values = source.to_list()
    return pl.Series(
        source.name, [None if p is None else values[p] for p in picks], dtype=source.dtype
    )


def _number_kind(source: pl.Series, function: str) -> str:
    dtype = source.dtype
    if dtype.is_integer():
        return "int"
    if dtype.is_float():
        return "dec"
    if isinstance(dtype, pl.Decimal):
        return "cur"
    raise NotSupportedError(f"{function} of a {dtype} column")


def _running_sum(source: pl.Series, parts: list[list[int]], height: int) -> pl.Series:
    _number_kind(source, "RUNNINGSUM")
    values = source.to_list()
    out: list[Any] = [None] * height
    for part in parts:
        total: Any = None
        for r in part:
            v = values[r]
            if v is not None:
                total = v if total is None else total + v
            out[r] = total
    if source.dtype.is_integer():
        for v in out:
            if v is not None:
                sc.check_int(v)
    return pl.Series(source.name, out, dtype=source.dtype)


def _moving_average(
    source: pl.Series, parts: list[list[int]], size: int, include: bool, height: int
) -> pl.Series:
    kind = _number_kind(source, "MOVINGAVERAGE")
    values = source.to_list()
    out: list[Any] = [None] * height
    for part in parts:
        for i, r in enumerate(part):
            end = i + 1 if include else i
            window = [values[j] for j in part[max(end - size, 0) : end]]
            numbers = [v for v in window if v is not None]
            if not numbers:
                continue
            if kind == "cur":
                average = sum(numbers, Decimal(0)) / len(numbers)
                if average != average.quantize(Decimal("0.0001")):
                    raise NotSupportedError(
                        "MOVINGAVERAGE of a Fixed Decimal Number with more than four decimals"
                    )
                out[r] = average
            else:
                out[r] = float(sum(numbers)) / len(numbers)
    dtype = source.dtype if kind == "cur" else pl.Float64
    return pl.Series(source.name, out, dtype=dtype)


# --- the public entry point --------------------------------------------------------------


def visual_calc(
    frame: pl.DataFrame,
    calculations: Mapping[str, Any],
    *,
    rows: Sequence[Any],
    order_by: Sequence[Any] = (),
) -> pl.DataFrame:
    """Add visual calculations to a visual's grid, as Power BI does.

    ``frame`` is the visual's data from :meth:`Model.evaluate`, usually
    ``SUMMARIZECOLUMNS`` with ``ROLLUPADDISSUBTOTAL`` so that it holds subtotal rows.
    ``rows`` is the rows axis: its group-by columns from the top of the hierarchy
    down, each as a column or a header (``"Region[Region]"``), paired with its
    ROLLUPADDISSUBTOTAL total column when the grid has subtotals::

        rows=[(Geo["Region"], "IsRegionTotal"), (Date["Year"], "IsYearTotal")]

    ``order_by`` is the axis's sort order: columns of the grid, each optionally followed
    by ``ASC`` or ``DESC`` (by default, the ``rows`` columns ascending).

    ``calculations`` maps each new column's name to its formula: DAX text as typed in
    Power BI (``"RUNNINGSUM([Sales])"``), an expression, or a function of the visual's
    columns (``lambda v: DIVIDE(v["Sales"], COLLAPSE(v["Sales"], ROWS))``). In the
    formula, ``[Name]`` is a column of the grid (``[Region]``, ``[Sales]``) or an earlier
    calculation. The calculations are added in order, as columns named ``[Name]``, and
    the grid's rows keep their order.

    Only the rows axis is supported. Anything this library can't yet reproduce exactly
    raises :class:`NotSupportedError`.
    """
    grid = _Grid(frame, rows, order_by)
    calc = _Calculator(grid)
    out = frame
    for name, formula in calculations.items():
        header = f"[{name}]"
        if header in out.columns:
            raise ValueError(f"the grid already has a column {header}")
        node = _formula(formula, calc)
        values = calc.values(node).alias(header)
        calc.add(name, values)
        out = out.with_columns(values)
    return out


def _formula(formula: Any, calc: _Calculator) -> Any:
    if isinstance(formula, str):
        from ._parser import parse

        return parse(formula, _NoModel())
    if callable(formula) and not isinstance(formula, Expr | Keyword):
        names: dict[str, None] = dict.fromkeys(calc.columns)
        return coerce(formula(_Columns(names)))
    return coerce(formula)
