"""Statistical aggregations (Phase 11): MEDIAN, PERCENTILE, STDEV, VAR and PRODUCT, with
their X iterators.

Rules checked in Power BI Desktop (``tests/golden/cases/statistics``):

* BLANK values are skipped. With no values left the result is BLANK. MEDIANX and
  PERCENTILEX are the exception: Power BI counts a BLANK as 0 for a column expression
  but returns BLANK for some others, so BLANK results there are refused.
* MEDIAN and PERCENTILE interpolate between neighbors the way Excel does. On Whole
  Number values the result stays a whole number when it lands on a value (or between two
  equal values), and is a decimal number when it is interpolated. On Currency values the
  result is Currency.
* STDEV.S and VAR.S of a single value are NaN (Power BI shows ``-nan(ind)``).
* PERCENTILE.INC wants k from 0 to 1, PERCENTILE.EXC from 1/(N+1) to N/(N+1). Other
  values are errors that IFERROR doesn't catch.

Currency into STDEV, VAR and PRODUCT is refused: Power BI rounds those results in ways
that weren't pinned down.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from decimal import Decimal
from typing import Any

from . import _scalar as sc
from ._evaluate import Context, Evaluator, StaticType, Value, infer_type
from ._iterators import iterate
from .errors import DaxError, NotSupportedError
from .types import DaxType

Handler = Callable[[Evaluator, list[Any], Context], Value]

_FOUR_PLACES = Decimal("0.0001")


def _column_values(ev: Evaluator, column: Any, ctx: Context, fn: str) -> list[Value]:
    if column.data_type not in (DaxType.INTEGER, DaxType.DECIMAL, DaxType.CURRENCY):
        raise DaxError(f"{fn} does not support expressions of type string/Boolean/date.")
    values = ev._visible_column(column, ctx).drop_nulls().to_list()
    if column.data_type is DaxType.CURRENCY:
        return [Decimal(v).quantize(_FOUR_PLACES) for v in values]
    if column.data_type is DaxType.DECIMAL:
        return [float(v) for v in values]
    return [int(v) for v in values]


def _iterated_values(ev: Evaluator, args: list[Any], ctx: Context, fn: str) -> list[Value]:
    values = iterate(ev, args[0], args[1], ctx)
    if fn.startswith(("MEDIANX", "PERCENTILEX")) and any(v is None for v in values):
        # Power BI counts BLANK as 0 for some expressions and returns BLANK for others.
        raise NotSupportedError(f"{fn} of an expression that is BLANK for some rows")
    values = [v for v in values if v is not None]
    for v in values:
        if isinstance(v, bool) or not isinstance(v, int | float | Decimal):
            raise NotSupportedError(f"{fn} of {sc.type_label(sc.type_of(v))} values")
    if any(isinstance(v, Decimal) for v in values) and not all(
        isinstance(v, Decimal) for v in values
    ):
        raise NotSupportedError(f"{fn} of Currency mixed with other numbers")
    if any(isinstance(v, float) for v in values):
        values = [float(v) for v in values]
    return values


def _getter(column_form: bool, fn: str) -> Callable[..., list[Value]]:
    if column_form:
        return lambda ev, args, ctx: _column_values(ev, args[0], ctx, fn)
    return lambda ev, args, ctx: _iterated_values(ev, args, ctx, fn)


# --- MEDIAN and PERCENTILE ----------------------------------------------------------------


def _k(ev: Evaluator, node: Any, ctx: Context, fn: str) -> float:
    k = ev.scalar(node, ctx)
    if k is None:
        raise NotSupportedError(f"{fn} with a BLANK k")
    if isinstance(k, bool) or not isinstance(k, int | float | Decimal):
        raise NotSupportedError(f"{fn} with a {sc.type_label(sc.type_of(k))} k")
    k = float(k)
    if not math.isfinite(k):
        raise NotSupportedError(f"{fn} with a k that isn't finite")
    return k


def _percentile(values: list[Value], k: float, exclusive: bool, fn: str) -> Value:
    n = len(values)
    if exclusive:
        h = k * (n + 1) - 1
        if h < -1e-9 or h > n - 1 + 1e-9:
            raise DaxError(
                "The percentile value should be in the range 1/(N+1)..N/(N+1) inclusive, "
                "where N is the number of data values."
            )
        if h < 0 or h > n - 1:  # rounding decides which side of the edge k falls on
            raise NotSupportedError(f"{fn} with k at the edge of its range")
    else:
        h = k * (n - 1)
    ordered = sorted(values)
    low = math.floor(h)
    frac = h - low
    if frac == 0 or low + 1 >= n or ordered[low] == ordered[low + 1]:
        return ordered[low]
    a, b = ordered[low], ordered[low + 1]
    if isinstance(a, Decimal):
        # Exact decimal interpolation; refuse results that Currency can't hold exactly.
        hd = Decimal(repr(k)) * (n + 1) - 1 if exclusive else Decimal(repr(k)) * (n - 1)
        result = a + (hd - low) * (b - a)
        if result != result.quantize(_FOUR_PLACES):
            raise NotSupportedError(f"{fn} of Currency values that needs rounding")
        return result.quantize(_FOUR_PLACES)
    return float(a) + frac * (float(b) - float(a))


def _median(column_form: bool, fn: str) -> Handler:
    get = _getter(column_form, fn)

    def handler(ev: Evaluator, args: list[Any], ctx: Context) -> Value:
        values = get(ev, args, ctx)
        return _percentile(values, 0.5, False, "MEDIAN") if values else None

    return handler


def _percentile_fn(column_form: bool, exclusive: bool, fn: str) -> Handler:
    get = _getter(column_form, fn)
    k_index = 1 if column_form else 2

    def handler(ev: Evaluator, args: list[Any], ctx: Context) -> Value:
        values = get(ev, args, ctx)
        k = _k(ev, args[k_index], ctx, fn)
        if not exclusive and (k < 0 or k > 1):
            raise DaxError("The percentile value should be in the range 0..1, inclusive.")
        if not values:
            if 0 < k < 1:
                return None
            raise NotSupportedError(f"{fn} with k of {k} over no values")
        return _percentile(values, k, exclusive, fn)

    return handler


# --- STDEV and VAR ------------------------------------------------------------------------


def _variance(values: list[Value], sample: bool) -> float:
    numbers = [float(v) for v in values]
    n = len(numbers)
    mean = math.fsum(numbers) / n
    squares = math.fsum((x - mean) ** 2 for x in numbers)
    divisor = n - 1 if sample else n
    return squares / divisor if divisor else math.nan


def _spread(column_form: bool, sample: bool, root: bool, fn: str) -> Handler:
    get = _getter(column_form, fn)

    def handler(ev: Evaluator, args: list[Any], ctx: Context) -> Value:
        values = get(ev, args, ctx)
        if not values:
            return None
        if any(isinstance(v, Decimal) for v in values):
            raise NotSupportedError(f"{fn} of Currency values")
        variance = _variance(values, sample)
        return math.sqrt(variance) if root and not math.isnan(variance) else variance

    return handler


def _product(ev: Evaluator, args: list[Any], ctx: Context) -> Value:
    values = _column_values(ev, args[0], ctx, "PRODUCT")
    if not values:
        return None
    if any(isinstance(v, Decimal) for v in values):
        raise NotSupportedError("PRODUCT of Currency values")
    product = 1.0
    for v in values:
        product *= float(v)
    return product


# --- types --------------------------------------------------------------------------------


def _ordered_type(source: StaticType) -> StaticType:
    """MEDIAN and PERCENTILE keep Decimal and Currency; on Whole Numbers the type depends
    on the value (a whole number or an interpolated decimal), so it is left open."""
    if source in (DaxType.DECIMAL, DaxType.CURRENCY):
        return source
    return None


def _column_type(args: list[Any]) -> StaticType:
    return _ordered_type(args[0].data_type)


def _iterated_type(args: list[Any]) -> StaticType:
    return _ordered_type(infer_type(args[1]))


SCALAR: dict[str, Handler] = {
    "MEDIAN": _median(True, "MEDIAN"),
    "MEDIANX": _median(False, "MEDIANX"),
    "PERCENTILE.INC": _percentile_fn(True, False, "PERCENTILE.INC"),
    "PERCENTILE.EXC": _percentile_fn(True, True, "PERCENTILE.EXC"),
    "PERCENTILEX.INC": _percentile_fn(False, False, "PERCENTILEX.INC"),
    "PERCENTILEX.EXC": _percentile_fn(False, True, "PERCENTILEX.EXC"),
    "STDEV.S": _spread(True, True, True, "STDEV.S"),
    "STDEV.P": _spread(True, False, True, "STDEV.P"),
    "STDEVX.S": _spread(False, True, True, "STDEVX.S"),
    "STDEVX.P": _spread(False, False, True, "STDEVX.P"),
    "VAR.S": _spread(True, True, False, "VAR.S"),
    "VAR.P": _spread(True, False, False, "VAR.P"),
    "VARX.S": _spread(False, True, False, "VARX.S"),
    "VARX.P": _spread(False, False, False, "VARX.P"),
    "PRODUCT": _product,
}

TYPES: dict[str, Callable[[list[Any]], StaticType]] = {
    "MEDIAN": _column_type,
    "PERCENTILE.INC": _column_type,
    "PERCENTILE.EXC": _column_type,
    "MEDIANX": _iterated_type,
    "PERCENTILEX.INC": _iterated_type,
    "PERCENTILEX.EXC": _iterated_type,
}
