"""Visual calculations: the API around visual_calc. Results are pinned down against
Power BI by the golden cases in tests/golden/cases/visual."""

from __future__ import annotations

import polars as pl
import pytest

import pythonic_dax as pdax
from pythonic_dax import (
    ASC,
    COLLAPSE,
    COLUMNS,
    DESC,
    FIRST,
    HIGHESTPARENT,
    LAST,
    ORDERBY,
    ROLLUPADDISSUBTOTAL,
    ROWS,
    RUNNINGSUM,
    SUM,
    SUMMARIZECOLUMNS,
    visual_calc,
)
from pythonic_dax.expr import ColumnName


@pytest.fixture
def setup() -> tuple[pdax.Model, pdax.Table, pl.DataFrame]:
    model = pdax.Model()
    sales = model.add_table(
        "Sales",
        pl.DataFrame(
            {
                "Region": ["East", "East", "West", "West"],
                "Year": [2023, 2024, 2023, 2024],
                "Amount": [10.0, 20.0, 5.0, 1.0],
            }
        ),
    )
    grid = model.evaluate(
        SUMMARIZECOLUMNS(
            ROLLUPADDISSUBTOTAL(sales["Region"], "IsRegionTotal", sales["Year"], "IsYearTotal"),
            {"Sales": SUM(sales["Amount"])},
        )
    )
    return model, sales, grid


def _rows(sales: pdax.Table) -> list[tuple[pdax.Column, str]]:
    return [(sales["Region"], "IsRegionTotal"), (sales["Year"], "IsYearTotal")]


def test_first_and_last_are_keywords_and_functions() -> None:
    assert pdax.Keyword("FIRST") == FIRST
    assert ORDERBY(ColumnName("x"), ASC).to_dax() == "ORDERBY([x], ASC)"
    assert FIRST(ColumnName("Sales"), ROWS).to_dax() == "FIRST([Sales], ROWS)"
    assert LAST(ColumnName("Sales"), HIGHESTPARENT).to_dax() == "LAST([Sales], HIGHESTPARENT)"
    assert RUNNINGSUM(ColumnName("Sales"), ROWS, LAST, -1).to_dax() == (
        "RUNNINGSUM([Sales], ROWS, LAST, -1)"
    )


def test_formulas_as_text_expressions_and_functions_agree(setup) -> None:  # type: ignore[no-untyped-def]
    _, sales, grid = setup
    out = visual_calc(
        grid,
        {
            "A": "RUNNINGSUM([Sales], HIGHESTPARENT)",
            "B": RUNNINGSUM(ColumnName("Sales"), HIGHESTPARENT),
            "C": lambda v: RUNNINGSUM(v.Sales, HIGHESTPARENT),
        },
        rows=_rows(sales),
    )
    assert out["[A]"].to_list() == out["[B]"].to_list() == out["[C]"].to_list()
    assert out.columns[: grid.width] == grid.columns  # the grid keeps its columns and row order
    assert out.select(grid.columns).equals(grid)


def test_later_calculations_use_earlier_ones_and_variables(setup) -> None:  # type: ignore[no-untyped-def]
    _, sales, grid = setup
    out = visual_calc(
        grid,
        {
            "Share": "DIVIDE([Sales], COLLAPSE([Sales], ROWS))",
            "Pct": "VAR s = [Share] RETURN ROUND(s * 100, 1)",
            "Change": "VAR p = PREVIOUS([Sales]) RETURN IF(NOT ISBLANK(p), [Sales] - p)",
        },
        rows=_rows(sales),
    )
    east_2024 = out.filter(
        (pl.col("Sales[Region]") == "East") & (pl.col("Sales[Year]") == 2024)
    ).row(0, named=True)
    assert east_2024["[Pct]"] == pytest.approx(66.7)
    assert east_2024["[Change]"] == pytest.approx(10.0)


def test_order_by_accepts_headers_names_and_columns(setup) -> None:  # type: ignore[no-untyped-def]
    _, sales, grid = setup
    calc = {"R": "RUNNINGSUM([Sales])"}
    a = visual_calc(grid, calc, rows=_rows(sales), order_by=["[Sales]", DESC])
    b = visual_calc(grid, calc, rows=_rows(sales), order_by=["Sales", DESC])
    assert a["[R]"].to_list() == b["[R]"].to_list()
    c = visual_calc(grid, calc, rows=_rows(sales), order_by=[sales["Region"], DESC, sales["Year"]])
    assert c["[R]"].to_list() != a["[R]"].to_list()


def test_visual_functions_are_refused_in_measures(setup) -> None:  # type: ignore[no-untyped-def]
    model, sales, _ = setup
    measure = model.add_measure("Bad", RUNNINGSUM(ColumnName("Amount")), table=sales)
    with pytest.raises(pdax.DaxError, match="visual calculation"):
        model.value(measure)


def test_columns_axis_is_not_supported(setup) -> None:  # type: ignore[no-untyped-def]
    _, sales, grid = setup
    with pytest.raises(pdax.NotSupportedError, match="COLUMNS"):
        visual_calc(grid, {"R": RUNNINGSUM(ColumnName("Sales"), COLUMNS)}, rows=_rows(sales))


def test_subtotals_for_only_some_levels_are_not_supported(setup) -> None:  # type: ignore[no-untyped-def]
    _, sales, grid = setup
    with pytest.raises(pdax.NotSupportedError, match="some levels"):
        visual_calc(
            grid,
            {"R": "RUNNINGSUM([Sales])"},
            rows=[(sales["Region"], "IsRegionTotal"), sales["Year"]],
        )


def test_total_rows_need_their_total_columns(setup) -> None:  # type: ignore[no-untyped-def]
    _, sales, grid = setup
    with pytest.raises(ValueError, match="subtotal rows"):
        visual_calc(grid, {"R": "RUNNINGSUM([Sales])"}, rows=[sales["Region"], sales["Year"]])


@pytest.mark.parametrize("formula", ["CALCULATE([Sales])", "COUNTROWS(FILTER({1}, TRUE))"])
def test_context_functions_are_not_supported(setup, formula: str) -> None:  # type: ignore[no-untyped-def]
    _, sales, grid = setup
    with pytest.raises(pdax.NotSupportedError):
        visual_calc(grid, {"X": formula}, rows=_rows(sales))


def test_model_measures_and_unknown_columns_are_errors(setup) -> None:  # type: ignore[no-untyped-def]
    model, sales, grid = setup
    total = model.add_measure("Total", SUM(sales["Amount"]), table=sales)
    with pytest.raises(pdax.DaxError, match="model measure"):
        visual_calc(grid, {"X": total * 2}, rows=_rows(sales))
    with pytest.raises(pdax.DaxError, match="cannot be found"):
        visual_calc(grid, {"X": "PREVIOUS([Nope])"}, rows=_rows(sales))


def test_blank_next_to_zero_in_the_sort_is_not_supported() -> None:
    grid = pl.DataFrame({"T[K]": ["a", "b", "c"], "[V]": [0.0, None, 2.0]})
    with pytest.raises(pdax.NotSupportedError, match="zero"):
        visual_calc(grid, {"R": "RUNNINGSUM([V])"}, rows=["T[K]"], order_by=["[V]"])
    out = visual_calc(grid, {"R": "RUNNINGSUM([V], ROWS, LAST)"}, rows=["T[K]"], order_by=["[V]"])
    assert out["[R]"].to_list() == [0.0, 2.0, 2.0]


def test_collapse_needs_the_parent_row() -> None:
    grid = pl.DataFrame(
        {
            "T[A]": ["x", "x", None],
            "T[B]": [1, None, None],
            "[TA]": [False, False, True],
            "[TB]": [False, True, True],
            "[V]": [1, None, 3],
        }
    ).filter(pl.col("[TB]").not_() | pl.col("[TA]"))  # drop the x subtotal row
    with pytest.raises(pdax.NotSupportedError, match="subtotal row"):
        visual_calc(
            grid, {"C": COLLAPSE(ColumnName("V"), ROWS)}, rows=[("T[A]", "TA"), ("T[B]", "TB")]
        )
