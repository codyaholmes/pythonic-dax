# Recipes for a new project

Short, copy-pasteable recipes for the things every new pythonic-dax project does:
set up, load data, add a date table, write measures, check numbers against Power BI,
and show them in a report. Each recipe links to the guide that explains it in full.

The examples use a tiny made-up coffee and tea shop. For a bigger practice data set,
use the coffee and tea star schema in the playground data (`playground-data/` in the
project files), which has the same shape.

> Every `python` block on this page runs in a test (`tests/test_docs.py`). The blocks
> before [the Streamlit page](#9-a-streamlit-page) run as `model.py`, and the block that
> starts with `# app.py` runs with Streamlit's test runner. So the recipes stay correct
> as the library changes.

**Contents**

1. [Set up a project](#1-set-up-a-project)
2. [Sample data](#2-sample-data)
3. [Load a star schema](#3-load-a-star-schema)
4. [Add a date table](#4-add-a-date-table)
5. [Write measures, in Python or DAX text](#5-write-measures-in-python-or-dax-text)
6. [Everyday measure patterns](#6-everyday-measure-patterns)
7. [Check a number against Power BI](#7-check-a-number-against-power-bi)
8. [Cards and tables for any front end](#8-cards-and-tables-for-any-front-end)
9. [A Streamlit page](#9-a-streamlit-page)
10. [Running totals and percent of parent](#10-running-totals-and-percent-of-parent)
11. [Start from a Power BI model](#11-start-from-a-power-bi-model)
12. [Pitfalls](#12-pitfalls)

## 1. Set up a project

The library isn't on PyPI, so install it from your local clone. In PowerShell:

```powershell
mkdir "C:\Projects\Coffee Report"
cd "C:\Projects\Coffee Report"
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e "C:\path\to\pythonic-dax[streamlit]"
```

* `-e` (editable) links the project to the clone, so a `git pull` in the clone updates
  every project that uses it, with no reinstall. Leave out `-e` to copy the current
  version instead, so later changes to the clone don't reach this project.
* `[streamlit]` adds Streamlit and Altair. Add `pandas` (`[streamlit,pandas]`) if you
  load pandas frames. Leave the brackets out for the engine alone.
* For a database, install its driver too, such as `pip install pyodbc` for SQL Server
  or `pip install connectorx` for `DatabaseURI`.

A layout that keeps the model apart from the app, so the model also works from a
notebook, a test or another front end:

```text
Coffee Report/
  .venv/
  data/              Parquet extracts (if the data doesn't come from a database)
  model.py           builds the model; never imports Streamlit
  app.py             the Streamlit page
  requirements.txt
```

Run the app with `streamlit run app.py`, with the virtual environment active.

## 2. Sample data

This block writes the made-up data the recipes use: three Parquet files and a store
table in a SQLite database. In a real project the files and database already exist.

```python
import datetime as dt
import sqlite3
from pathlib import Path

import polars as pl

DATA = Path("data")
DATA.mkdir(exist_ok=True)

pl.DataFrame(
    {
        "ProductKey": [1, 2, 3, 4],
        "Product": ["House Blend", "Espresso Roast", "Green Tea", "Chai"],
        "Category": ["Coffee", "Coffee", "Tea", "Tea"],
        "UnitCost": [4.0, 5.0, 2.5, 3.0],
    }
).write_parquet(DATA / "product.parquet")

pl.DataFrame(
    {
        "CustomerKey": [1, 2, 3],
        "Customer": ["Avery", "Blake", "Casey"],
        "LoyaltyTier": ["Gold", "Silver", "Gold"],
    }
).write_parquet(DATA / "customer.parquet")

order_dates = [
    dt.date(2024, 1, 5),
    dt.date(2024, 1, 5),
    dt.date(2024, 2, 10),
    dt.date(2024, 6, 1),
    dt.date(2025, 1, 7),
    dt.date(2025, 2, 11),
    dt.date(2025, 2, 20),
    dt.date(2025, 6, 3),
]
pl.DataFrame(
    {
        "OrderID": [1, 1, 2, 3, 4, 5, 6, 7],
        "OrderDate": order_dates,
        "ShipDate": [d + dt.timedelta(days=2) for d in order_dates],
        "CustomerKey": [1, 1, 2, None, 1, 3, None, 2],  # None: a guest checkout
        "StoreKey": [1, 1, 2, 1, 99, 2, 1, 99],
        "ProductKey": [1, 3, 2, 4, 1, 3, 2, 1],
        "Quantity": [2, 1, 1, 3, 4, 2, 1, 2],
        "UnitPrice": [12.0, 8.0, 14.0, 6.0, 12.0, 8.0, 14.0, 12.0],
    }
).write_parquet(DATA / "sales.parquet")

connection = sqlite3.connect(":memory:")
connection.execute("CREATE TABLE store (StoreKey INTEGER, Store TEXT, Channel TEXT)")
connection.executemany(
    "INSERT INTO store VALUES (?, ?, ?)",
    [(1, "Downtown", "In store"), (2, "Riverside", "In store"), (99, "Online", "Online")],
)
```

## 3. Load a star schema

Add each table from its source, set the column properties you want reports to show,
then relate the fact table to each dimension. More: [Tables](building-a-model.md#3-tables),
[Columns](building-a-model.md#4-columns-and-their-metadata),
[Relationships](building-a-model.md#6-relationships).

```python
import pythonic_dax as pdax
from pythonic_dax.sources import Database, Parquet

model = pdax.Model(description="Made-up coffee and tea shop.")

Sales = model.add_table(
    "Sales",
    Parquet(DATA / "sales.parquet"),
    description="One row per order line.",
    columns={
        "UnitPrice": {"data_type": "currency", "format_string": "$#,0.00"},
        "ProductKey": {"is_hidden": True},
        "CustomerKey": {"is_hidden": True},
        "StoreKey": {"is_hidden": True},
    },
)
Product = model.add_table("Product", Parquet(DATA / "product.parquet"))
Customer = model.add_table(
    "Customer",
    Parquet(DATA / "customer.parquet"),
    columns={
        "LoyaltyTier": {
            "display_name": "Loyalty tier",
            "description": "The customer's tier. Guest checkouts show as (Blank).",
        }
    },
)
Store = model.add_table("Store", Database("SELECT * FROM store", connection))

model.add_relationship(Sales["ProductKey"], Product["ProductKey"])
model.add_relationship(Sales["CustomerKey"], Customer["CustomerKey"])
model.add_relationship(Sales["StoreKey"], Store["StoreKey"])
```

* **Sources:** `Parquet` takes a path, a glob (`"data/sales/*.parquet"`) or a list.
  `Database("SELECT ...", connection)` takes any open DBAPI2 connection (pyodbc,
  psycopg, sqlite3, duckdb) or a SQLAlchemy engine. `DatabaseURI("SELECT ...",
  "mssql://...")` takes a connection string and is faster for big pulls. A DataFrame
  works too.
* **Keys are one-to-many:** the dimension's key must be unique, as in Power BI, or
  `add_relationship` raises `ModelError`. Fact keys with no match, such as the blank
  `CustomerKey` of a guest, land on the dimension's blank row.
* **Reload:** `model.refresh()` reads every source again, like a dataset refresh.

## 4. Add a date table

Time intelligence needs a marked date table with one row per day. Cover whole years,
from the earliest to the latest date in the facts. Give the month name a sort-by
column, so it sorts Jan, Feb, Mar. More: [The date table](building-a-model.md#7-the-date-table).

```python
def calendar(first, last):
    """One row per day, from January 1 of the first year to December 31 of the last."""
    days = pl.date_range(dt.date(first.year, 1, 1), dt.date(last.year, 12, 31), "1d", eager=True)
    return pl.DataFrame({"Date": days}).with_columns(
        Year=pl.col("Date").dt.year().cast(pl.Int64),
        Quarter=pl.format("Q{}", pl.col("Date").dt.quarter()),
        Month=pl.col("Date").dt.strftime("%b"),
        MonthNumber=pl.col("Date").dt.month().cast(pl.Int64),
    )


first = min(Sales["OrderDate"].values.min(), Sales["ShipDate"].values.min())
last = max(Sales["OrderDate"].values.max(), Sales["ShipDate"].values.max())
Date = model.add_table("Date", calendar(first, last), columns={"MonthNumber": {"is_hidden": True}})
Date["Month"].sort_by_column = Date["MonthNumber"]
Date.mark_as_date_table("Date")

model.add_relationship(Sales["OrderDate"], Date["Date"])
model.add_relationship(Sales["ShipDate"], Date["Date"], active=False)  # for USERELATIONSHIP
```

## 5. Write measures, in Python or DAX text

Keep measures in a table of their own, as many Power BI models do. Write them with the
Python functions, or paste DAX text from Power BI and parse it. Both build the same
expression, so mix them freely. More: [Measures](building-a-model.md#9-measures),
[DAX text](building-a-model.md#12-dax-text).

```python
from pythonic_dax import SUMX

Measures = model.add_table("Measures", pl.DataFrame())

sales_amount = model.add_measure(
    "Sales Amount",
    SUMX(Sales, Sales["Quantity"] * Sales["UnitPrice"]),
    table=Measures,
    display_name="Sales",
    description="Quantity times unit price.",
    format_string="$#,0",
)

# Pasted from Power BI: name -> (DAX, format string). A measure can use the ones above it.
DAX_MEASURES = {
    "Units": ("SUM(Sales[Quantity])", "#,0"),
    "Cost": ("SUMX(Sales, Sales[Quantity] * RELATED(Product[UnitCost]))", "$#,0"),
    "Margin %": ("DIVIDE([Sales Amount] - [Cost], [Sales Amount])", "0.0%"),
}
for name, (dax, fmt) in DAX_MEASURES.items():
    model.add_measure(name, model.parse_dax(dax), table=Measures, format_string=fmt)
```

Anywhere you have the model, `model["Margin %"]` looks a measure up by name. Use the
variable (`sales_amount`) in the file that defines it, and `model["..."]` elsewhere.

## 6. Everyday measure patterns

Year to date, last year, growth, share of total, the inactive ship-date relationship,
and counts that skip guests. More: [Time intelligence and relationships in
measures](building-a-model.md#time-intelligence-and-relationships-in-measures).

```python
from pythonic_dax import (
    ALL,
    ALLSELECTED,
    CALCULATE,
    DISTINCTCOUNTNOBLANK,
    DIVIDE,
    ISBLANK,
    SAMEPERIODLASTYEAR,
    TOTALYTD,
    USERELATIONSHIP,
)


def measure(name, expression, fmt, **properties):
    return model.add_measure(name, expression, table=Measures, format_string=fmt, **properties)


sales_ly = measure("Sales LY", CALCULATE(sales_amount, SAMEPERIODLASTYEAR(Date["Date"])), "$#,0")
measure("Sales YTD", TOTALYTD(sales_amount, Date["Date"]), "$#,0")
measure("Sales YoY %", DIVIDE(sales_amount - sales_ly, sales_ly), "+0.0%;-0.0%;0.0%")
measure(
    "% of All Products",
    DIVIDE(sales_amount, CALCULATE(sales_amount, ALL(Product))),
    "0.0%",
    description="Share of every product's sales, whatever products are filtered.",
)
measure(
    "% of Selected Products",
    DIVIDE(sales_amount, CALCULATE(sales_amount, ALLSELECTED(Product))),
    "0.0%",
    description="Share of the products the slicers leave in.",
)
measure(
    "Sales by Ship Date",
    CALCULATE(sales_amount, USERELATIONSHIP(Sales["ShipDate"], Date["Date"])),
    "$#,0",
)
measure(
    "Customers",
    DISTINCTCOUNTNOBLANK(Sales["CustomerKey"]),
    "#,0",
    description="Known customers who bought. Guest checkouts aren't counted.",
)
measure("Guest Sales", CALCULATE(sales_amount, ISBLANK(Sales["CustomerKey"])), "$#,0")
```

## 7. Check a number against Power BI

`model.value` returns one plain Python value, as a card shows, with optional
`CALCULATE` filters. BLANK is `None`. `model.to_dax_query` writes the DAX query for a
visual, with its measures, to paste into Power BI Desktop's DAX query view and
compare. More: [Querying the model](building-a-model.md#11-querying-the-model).

```python
from pythonic_dax import SUMMARIZECOLUMNS

assert model.value(sales_amount) == 166.0
assert model.value(sales_amount, Date["Year"] == 2025) == 102.0
assert model.value("Sales LY", Date["Year"] == 2025) == 64.0
assert model.value("Customers") == 3
assert model.value("Guest Sales") == 32.0
assert model.value(sales_amount, Date["Year"] == 2023) is None  # BLANK

print(model.to_dax_query(SUMMARIZECOLUMNS(Date["Year"], {"Sales": sales_amount, "LY": sales_ly})))
```

## 8. Cards and tables for any front end

`pythonic_dax.report.Report` holds a page's slicer selections and turns visuals into
queries as Power BI's report canvas does. It returns plain values and Polars frames,
already sorted, totaled, labeled with display names and formatted with format
strings, so any front end can draw them.

```python
from pythonic_dax.report import Report

report = Report(model)
report.select(Date["Year"], [2025])  # a slicer; an empty list clears it
report.select(Store["Channel"], ["In store"])

card = report.card(sales_amount)
assert (card.label, card.text) == ("Sales", "$30")  # display name, formatted value

visual = report.table([Product["Category"]], [sales_amount, model["Margin %"]])
visual.data  # raw values: columns "Product[Category]", "[Sales Amount]", "[Margin %]"
visual.text  # the same rows as text, headed "Category", "Sales", "Margin %"
assert visual.text["Category"].to_list() == ["Coffee", "Tea", "Total"]
```

* **Total row:** last, as the measure evaluated over all the rows (not a sum of
  them), as in Power BI. Pass `totals=False` to leave it out.
* **Order:** by the row columns' sort-by columns, or `sort_by=` a measure with
  `descending=True`.
* **Other helpers:** `report.select_range(Date["Date"], start, end)` for a between
  slicer, `report.choices(column)` for a slicer's values, `report.fields()` for a field
  picker.

For full control of charts and number formats in Streamlit, see
[Using a model with Streamlit](streamlit.md).

## 9. A Streamlit page

`pythonic_dax.streamlit` draws a `Report` with Streamlit widgets: slicers, cards with
a delta, bar and line charts, and tables. Clicking a bar or table row filters the other
visuals, like Power BI's cross-filtering. Labels use display names, tooltips use
descriptions, and values use format strings.

```python
# app.py
import streamlit as st

import pythonic_dax.streamlit as pst
from model import Customer, Date, Product, Store, model

st.set_page_config(page_title="Coffee sales", layout="wide")
report = pst.report(model)

with st.sidebar:
    pst.dropdown(report, Date["Year"], default=2025)
    pst.multiselect(report, Store["Channel"])
    pst.multiselect(report, Customer["LoyaltyTier"])

cards = st.columns(3)
with cards[0]:
    pst.card(report, model["Sales Amount"], delta=model["Sales YoY %"])
with cards[1]:
    pst.card(report, model["Margin %"])
with cards[2]:
    pst.card(report, model["Customers"])

st.subheader("Sales by month")
pst.bar_chart(report, Date["Month"], model["Sales Amount"], key="by_month")

st.subheader("Products")
pst.table(
    report,
    [Product["Product"]],
    [model["Sales Amount"], model["Units"], model["Margin %"]],
    key="by_product",
    sort_by=model["Sales Amount"],
    descending=True,
)
```

* **Build once:** `from model import ...` builds the model the first time only, and
  every rerun and user shares it. If the build takes arguments (a data size, a
  database), decorate a build function with `@pst.cached_model` instead. Treat the model
  as read-only in app code.
* **The full demo:** `examples/sales_report/app.py` adds a date range slicer, more
  cards and a second chart.

## 10. Running totals and percent of parent

Visual calculations run on a query's result, as in Power BI. Write them as you would in
Power BI's formula bar. More: [Visual calculations](visual-calculations.md).

```python
from pythonic_dax import HIGHESTPARENT, visual_calc

grid = model.evaluate(SUMMARIZECOLUMNS(Date["Year"], Date["MonthNumber"], {"Sales": sales_amount}))
result = visual_calc(
    grid,
    {"Running in year": "RUNNINGSUM([Sales], HIGHESTPARENT)"},
    rows=[Date["Year"], Date["MonthNumber"]],
)
assert result.filter(pl.col("Date[Year]") == 2025)["[Running in year]"].max() == 102.0
```

## 11. Start from a Power BI model

If the model already exists in Power BI, save the report as a Power BI project
(`.pbip`) and import its `.SemanticModel` folder. Measures, calculated columns,
relationships and metadata come across. You supply the data, here with one Parquet
file per table. More: [Importing a Power BI model](building-a-model.md#13-importing-a-power-bi-model).

```python
# Data for the example model in this repository (tests/fixtures/shop.SemanticModel).
Path("pbip-data").mkdir(exist_ok=True)
pl.DataFrame(
    {"product_key": [1, 2], "color": ["Red", "Blue"], "launch_date": [dt.date(2023, 1, 1)] * 2}
).write_parquet("pbip-data/Product.parquet")
pl.DataFrame(
    {
        "product_key": [1, 2, 2],
        "order_date": [dt.date(2024, 1, 5)] * 3,
        "ship_date": [dt.date(2024, 1, 9)] * 3,
        "qty": [1, 2, 3],
        "price": [10.0, 5.5, 5.5],
    }
).write_parquet("pbip-data/Sales.parquet")

shop = pdax.from_tmdl(
    "tests/fixtures/shop.SemanticModel",  # your report's "<name>.SemanticModel" folder
    data={table: Parquet(f"pbip-data/{table}.parquet") for table in ["Product", "Sales"]},
)
assert shop.value("Total Sales") == 37.5
for note in shop.import_notes:  # what was left out or needs attention
    print(note)
```

* `data` maps each import table to its source. Tables with no data columns, such as a
  measures table, can be left out.
* `measures=False` imports the tables and relationships but not the measures, to write
  your own. `skip_tables=[...]` leaves tables out.
* `overrides={"Measure name": "other DAX"}` replaces a measure that uses something
  the engine doesn't evaluate.

## 12. Pitfalls

| Watch for | What to do |
|---|---|
| Result headers are `Date[Month]` and `[Sales Amount]`, but DAX writes `'Date'[Month]`. | Build headers from `column.table.name` and `column.name`, or use `Report`, which names fields for you. |
| `model.evaluate` returns rows in no particular order. | Sort on the sort-by column, or use `Report`, which does. |
| Rows where every measure is BLANK are left out, as in Power BI. | Expected. Add a measure that is never blank only if you want every row. |
| Currency columns come back as Polars `Decimal`. | Cast to `Float64` only for charts. `Report` text is already formatted. |
| Text is compared without regard to case, and keys `"abc"` and `"ABC"` are the same value. | Clean keys at the source if case matters to you. See [Text that differs only by case](building-a-model.md#text-that-differs-only-by-case). |
| `mark_as_date_table` fails. | The column needs one row per day, no gaps, no blanks, no time of day. Use the calendar recipe above. |
| `NotSupportedError` | The engine can't be sure of Power BI's answer, so it refuses. Don't catch it and fall back; rewrite the measure, or check [What's left out](scope.md). |
| Many-to-many relationships, DirectQuery, field parameters, calculation groups, RLS | Not supported. See [What's left out](scope.md) for what to do instead. |
| Changing the model inside a Streamlit app | The model is shared by every user. Build it in `model.py`; keep per-user choices in `st.session_state`. |
