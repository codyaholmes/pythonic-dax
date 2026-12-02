"""Phase 11: statistics, FIRSTNONBLANK and friends, the PATH functions and other common
functions.

Values checked against Power BI are golden cases (tests/golden/cases/statistics,
time-intelligence/firstnonblank*, library/path*, library/networkdays and
library/text-and-number-extras). These tests cover refusals and the clock.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import polars as pl
import pytest

import pythonic_dax as pdax
from pythonic_dax import (
    BLANK,
    CALCULATE,
    FIRSTNONBLANK,
    IF,
    MEDIAN,
    MEDIANX,
    PATH,
    PATHITEM,
    PATHLENGTH,
    PERCENTILE_INC,
    PERCENTILEX_INC,
    PRODUCT,
    ROW,
    STDEV_S,
    SUM,
    SUMX,
    UNICHAR,
    UTCNOW,
    UTCTODAY,
    VAR_P,
)


@pytest.fixture
def model() -> pdax.Model:
    m = pdax.Model()
    m.add_table(
        "Sales",
        pl.DataFrame(
            {
                "Id": [1, 2, 3, 4],
                "Parent": [None, 1, 1, 2],
                "Amount": [10.0, 5.5, 7.25, 100.0],
                "Price": [Decimal("1.5"), Decimal("2.25"), Decimal("1"), Decimal("1")],
                "Name": ["a", "A", "b", "c"],
            }
        ),
        columns={"Price": {"data_type": "currency"}},
    )
    return m


def value(model: pdax.Model, expr: Any) -> Any:
    return model.evaluate(ROW("v", expr)).item()


def test_python_names_use_underscores_for_dots(model: pdax.Model) -> None:
    sales = model.table("Sales")
    assert STDEV_S(sales["Amount"]).to_dax() == "STDEV.S(Sales[Amount])"
    assert model.parse_dax("STDEV.S(Sales[Amount])").to_dax() == "STDEV.S(Sales[Amount])"


def test_currency_median_that_needs_rounding_is_refused(model: pdax.Model) -> None:
    sales = model.table("Sales")
    assert value(model, MEDIAN(sales["Price"])) == Decimal("1.25")
    with pytest.raises(pdax.NotSupportedError, match="needs rounding"):
        value(model, PERCENTILE_INC(sales["Price"], 0.6137))


@pytest.mark.parametrize(
    "build",
    [
        lambda s: STDEV_S(s["Price"]),
        lambda s: VAR_P(s["Price"]),
        lambda s: PRODUCT(s["Price"]),
        lambda s: MEDIANX(s, IF(s["Amount"] > 6, s["Amount"])),
        lambda s: PERCENTILEX_INC(s, IF(s["Amount"] > 6, s["Amount"]), 0.5),
        lambda s: CALCULATE(SUMX(s, PATHLENGTH(PATH(s["Id"], s["Parent"]))), s["Id"] > 1),
        lambda s: UNICHAR(55296),
        lambda s: PATHITEM("a|b", 1, pdax.INTEGER),
    ],
)
def test_unverified_behavior_is_refused(model: pdax.Model, build: Any) -> None:
    with pytest.raises(pdax.NotSupportedError):
        value(model, build(model.table("Sales")))


def test_firstnonblank_refuses_case_variants_and_row_context(model: pdax.Model) -> None:
    sales = model.table("Sales")
    first = model.evaluate(FIRSTNONBLANK(sales["Name"], SUM(sales["Amount"])))
    assert first.to_series().to_list() == ["a"]  # "A" is stored as "a", the first loaded
    strict = pdax.Model(text_spellings="refuse")
    t = strict.add_table("T", pl.DataFrame({"Name": ["a", "A"], "Amount": [1, 2]}))
    with pytest.raises(pdax.NotSupportedError, match="differ only by case"):
        strict.evaluate(FIRSTNONBLANK(t["Name"], SUM(t["Amount"])))
    with pytest.raises(pdax.NotSupportedError, match="row context"):
        value(model, SUMX(sales, pdax.COUNTROWS(FIRSTNONBLANK(sales["Id"], 1))))


def test_firstnonblank_of_blank_is_empty(model: pdax.Model) -> None:
    sales = model.table("Sales")
    assert model.evaluate(FIRSTNONBLANK(sales["Id"], BLANK())).height == 0


def test_utc_clock() -> None:
    m = pdax.Model()
    m.add_table("T", pl.DataFrame({"x": [1]}))
    now = m.evaluate(ROW("n", UTCNOW(), "d", UTCTODAY())).row(0)
    utc = dt.datetime.now(dt.UTC).replace(tzinfo=None)
    assert abs((utc - now[0]).total_seconds()) < 60
    assert now[1] == dt.datetime(now[1].year, now[1].month, now[1].day)
    assert abs((utc - now[1]).days) <= 1
