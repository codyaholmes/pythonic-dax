# Pythonic DAX

Python functions that behave like DAX in Power BI. Build a semantic model over Polars
data, write measures with `CALCULATE`, `SUMX`, `FILTER` and the rest, and query it the
way a Power BI report does. Use it as the calculation engine behind Streamlit, Dash,
FastAPI, a notebook or any other Python front end.

> **Guiding ethos:** the Python should operate as closely as possible to how DAX works
> in Power BI today. When the engine can't be sure it would give Power BI's answer, it
> raises `pythonic_dax.NotSupportedError` instead of guessing.

```python
import pythonic_dax as pdax
from pythonic_dax import ALL, CALCULATE, DIVIDE, SUM, SUMMARIZECOLUMNS

model = pdax.Model()
Sales = model.add_table("Sales", sales_df)  # a Polars or pandas DataFrame, Parquet, SQL...
Product = model.add_table("Product", product_df)
model.add_relationship(Sales["ProductKey"], Product["ProductKey"])

total = model.add_measure("Total Sales", SUM(Sales["Amount"]))
share = model.add_measure("Share", DIVIDE(total, CALCULATE(total, ALL(Product))))

model.evaluate(SUMMARIZECOLUMNS(Product["Color"], {"Total": total, "Share": share}))
model.value(total, Product["Color"] == "Red")  # one value, as a card shows it
```

## Start here

**[Recipes for a new project](docs/recipes.md)** has short, copy-pasteable recipes for
what every project does: set up, load a star schema, add a date table, write measures
in Python or DAX text, check a number against Power BI, build cards and tables, and
show them in Streamlit.

## Install

The library isn't on PyPI. Install it from a clone (Python 3.11 or newer):

```bash
pip install -e path/to/pythonic-dax              # the engine: Polars only
pip install -e "path/to/pythonic-dax[streamlit]" # plus the optional Streamlit helpers
pip install -e "path/to/pythonic-dax[pandas]"    # to load pandas DataFrames
```

## Guides

* [Recipes for a new project](docs/recipes.md): the start-here page.
* [Building a model](docs/building-a-model.md): tables and their sources, column
  metadata, data types, relationships, the date table, calculated columns, measures,
  operators and `VAR`, queries, DAX text, importing a Power BI model and `describe()`.
* [Using a model with Streamlit](docs/streamlit.md): building the model once, slicers
  as filters, preparing query results for charts and tables, and formatting values as
  Power BI does.
* [Visual calculations](docs/visual-calculations.md): running sums, moving averages,
  previous and next values and percent of parent on a query's result grid.
* [What's left out](docs/scope.md): Power BI features that are out of scope or set
  aside, and known limits.

## What it does

* **A semantic model like Power BI's.** Tables load from DataFrames, Parquet, CSV or SQL
  (Import mode: read once, reloaded by `model.refresh()`). Relationships follow Power
  BI's rules, including the hidden blank row, inactive relationships for
  `USERELATIONSHIP` and filtering both ways. Tables, columns and measures carry
  descriptions, display names, format strings, folders, sort-by columns and the other
  Power BI properties.
* **DAX as Python functions.** More than 220 DAX functions, each a Python function that
  builds a lazy expression and checks its arguments the way Power BI does: `CALCULATE`
  and its modifiers, iterators, table functions, `SUMMARIZECOLUMNS` with subtotals,
  window functions, time intelligence, statistics, text, math, dates and `FORMAT`.
  Python operators map to DAX operators.
* **DAX text too.** `model.parse_dax()` and `model.evaluate_dax()` read DAX, and
  `pdax.from_tmdl()` / `pdax.from_bim()` import a Power BI model's tables, relationships,
  measures, calculated columns and tables, and metadata. You supply the data.
  `model.to_dax_query()` prints any Python query as DAX to paste into Desktop.
* **Front-end agnostic.** `pythonic_dax.report` turns slicer selections into filters
  and runs visuals as `SUMMARIZECOLUMNS` queries, with total rows and cross-filtering
  as in a Power BI report. It returns Polars frames and formatted text and imports no UI
  framework. `pythonic_dax.streamlit` is an optional add-on with slicers, cards, tables
  and charts, and `streamlit_format` / `streamlit_values` make Streamlit show numbers
  exactly as Power BI does.
* **Visual calculations.** `pdax.visual_calc` adds `RUNNINGSUM`, `MOVINGAVERAGE`,
  `PREVIOUS`, `NEXT`, `FIRST`, `LAST` and `COLLAPSE` to a query's result grid, with
  Power BI's levels, sort, reset and BLANK rules.
* **Fast enough for reports.** Aggregations run as Polars column operations where that
  gives the same answer, and fall back to the exact engine otherwise. A typical report
  visual over 10 million rows takes under a second (see `benchmarks/`).

![The demo sales report](docs/sales-report.png)

The demo above is in `examples/sales_report`:

```bash
pip install -e ".[streamlit]"
streamlit run examples/sales_report/app.py
```

## How it matches Power BI

Answers are checked against Power BI Desktop. Each golden case in `tests/golden/cases`
holds a small made-up model, a query in Python and in DAX, and the result Power BI
returned for it, down to BLANK versus 0, column types and currency rounding. Every case
runs with and without the fast paths, and its DAX also runs through the parser. A case
that pins down a refusal checks that the engine refuses. See
[tests/golden/README.md](tests/golden/README.md).

What the engine can't reproduce exactly, such as an order Power BI settles internally
or text it would read by its own locale rules, raises `NotSupportedError`. Features left
out on purpose (many-to-many relationships, DirectQuery, field parameters, calculation
groups, row-level security) are listed in [What's left out](docs/scope.md).

## Development

```bash
pip install -e ".[dev,pandas,streamlit]"
ruff check . && ruff format --check . && mypy && pytest
```

DAX function signatures live in `src/pythonic_dax/_specs.py`. After changing them, run
`python scripts/generate_functions.py` to regenerate `_functions.py`. Every behavior
change needs a golden case, preferably captured from Power BI Desktop.
