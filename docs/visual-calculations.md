# Visual calculations

In Power BI a *visual calculation* is a column added to one visual's data, such as a
running total down a matrix or a percent of parent. It isn't part of the model: it runs
after the visual's query, on the grid the query returned, and never changes filter
context.

`pythonic_dax.visual_calc` does the same thing to a query's result. You run the
visual's query with `model.evaluate`, then pass the result (a Polars DataFrame) to
`visual_calc`, which gives it back with one column per calculation. Nothing about it
depends on Streamlit or any other front end: the frame just gains columns.

## A matrix with subtotals

A matrix with Region and Year on rows is `SUMMARIZECOLUMNS` with
`ROLLUPADDISSUBTOTAL`, which adds a subtotal row per region and a grand total row:

```python
import polars as pl

import pythonic_dax as pdax
from pythonic_dax import (
    COLLAPSE,
    DESC,
    DIVIDE,
    HIGHESTPARENT,
    ROLLUPADDISSUBTOTAL,
    ROWS,
    RUNNINGSUM,
    SUM,
    SUMMARIZECOLUMNS,
    visual_calc,
)

model = pdax.Model()
sales = model.add_table(
    "Sales",
    pl.DataFrame(
        {
            "Region": ["East", "East", "East", "West", "West"],
            "Year": [2023, 2024, 2025, 2023, 2024],
            "Amount": [10.0, 20.0, 30.0, 5.0, 15.0],
        }
    ),
)
total = model.add_measure("Total Sales", SUM(sales["Amount"]), table=sales)

grid = model.evaluate(
    SUMMARIZECOLUMNS(
        ROLLUPADDISSUBTOTAL(sales["Region"], "IsRegionTotal", sales["Year"], "IsYearTotal"),
        {"Sales": total},
    )
)
```

Tell `visual_calc` the rows axis: the group-by columns from the top of the hierarchy
down, each with its ROLLUPADDISSUBTOTAL total column. Then write each calculation as
you would in Power BI's formula bar, where `[Sales]` is the grid's column:

```python
result = visual_calc(
    grid,
    {
        "Running": "RUNNINGSUM([Sales])",
        "Running in region": "RUNNINGSUM([Sales], HIGHESTPARENT)",
        "Change": "[Sales] - PREVIOUS([Sales])",
        "% of parent": "DIVIDE([Sales], COLLAPSE([Sales], ROWS))",
    },
    rows=[(sales["Region"], "IsRegionTotal"), (sales["Year"], "IsYearTotal")],
)

east_2024 = result.filter(
    (pl.col("Sales[Region]") == "East") & (pl.col("Sales[Year]") == 2024)
).row(0, named=True)
assert east_2024["[Running]"] == 30.0  # East 2023 + East 2024
assert east_2024["[% of parent]"] == 20.0 / 60.0  # East 2024 / East
```

The new columns are named `[Running]`, `[% of parent]` and so on, like the other
named columns of a query. The grid keeps its rows in the same order.

## Writing calculations in Python

A calculation can also be an expression, or a function of the visual's columns, in
the same style as `VAR`:

```python
result = visual_calc(
    grid,
    {
        "Running": lambda v: RUNNINGSUM(v["Sales"], HIGHESTPARENT),
        "% of parent": lambda v: DIVIDE(v["Sales"], COLLAPSE(v["Sales"], ROWS)),
    },
    rows=[(sales["Region"], "IsRegionTotal"), (sales["Year"], "IsYearTotal")],
    order_by=["[Sales]", DESC],  # the visual sorted by Sales, largest first
)
```

Later calculations can use earlier ones by name (`[Running]`).

## How Power BI evaluates them

These rules were measured in Power BI Desktop and are pinned down by the golden cases
in `tests/golden/cases/visual`.

* **Each level on its own.** The grand total, the Region subtotals, the Year rows and
  so on each form a level. `RUNNINGSUM`, `MOVINGAVERAGE`, `PREVIOUS`, `NEXT`, `FIRST`
  and `LAST` run along the rows of the current row's own level: a running sum on a
  subtotal row adds up subtotals, never detail rows.
* **Sort order.** Each level is sorted by `order_by` (by default the rows columns,
  ascending). Ties are broken by the rows columns in hierarchy order, ascending. A sort
  on a value is flat within a level, not nested under each parent.
* **BLANK in the sort.** A BLANK number sorts as zero and BLANK text before all other
  text. The functions' `blanks` argument, `FIRST` or `LAST`, puts BLANK first or last
  whichever way the sort goes.
* **Reset.** `NONE` (the default) runs along the whole level. `HIGHESTPARENT` restarts
  for each value of the top column and `LOWESTPARENT` for each parent. A number N
  restarts for each value of the first N columns; -N restarts for each parent N levels
  up.
* **COLLAPSE** gives its expression's value on the parent row, or N levels up with a
  third argument, and the row's own value at the top. `COLLAPSEALL` gives the grand
  total. COLLAPSE reads the real subtotal rows, so it's right for measures that don't
  add up, such as a distinct count.
* **BLANK values.** `RUNNINGSUM` skips BLANK and is BLANK until the first number.
  `MOVINGAVERAGE(<column>, <windowSize>[, <includeCurrent>])` averages the numbers in
  its window and is BLANK when there are none. `PREVIOUS`, `NEXT`, `FIRST` and `LAST`
  return the value they land on, BLANK included.
* **Types.** Whole numbers stay whole numbers, except in `MOVINGAVERAGE`, which gives a
  Decimal Number. Fixed Decimal (currency) values stay Fixed Decimal.

A grid without subtotal rows (no ROLLUPADDISSUBTOTAL) has one level, so pass the rows
columns alone: `rows=[sales["Region"], sales["Year"]]`.

## What's refused

Anything the library can't yet reproduce exactly raises `NotSupportedError`: the
`COLUMNS` axis of a matrix, a grid with subtotals for only some levels, the other
visual calculation functions (`RANGE`, `LOOKUP`, `ISATLEVEL`, `EXPAND` and so on),
aggregations, iterators and `CALCULATE` inside a calculation, and a sort where BLANK
sits next to zero or empty text with the default blanks setting. As in Power BI,
`RUNNINGSUM`, `MOVINGAVERAGE`, `PREVIOUS`, `NEXT`, `FIRST` and `LAST` take a column of
the visual, not an expression, and using them in a measure is an error.
