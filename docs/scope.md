# What pythonic-dax leaves out

pythonic-dax aims to give the same answer Power BI gives. When it can't be sure of
that, it raises `pythonic_dax.NotSupportedError` instead of guessing. Some Power BI
features are left out on purpose. They are listed here so nobody mistakes them for
bugs.

## Not planned

These were decided against. Using them raises `NotSupportedError`, including when a
Power BI model that has them is imported.

| Feature | Why it's left out | What to do instead |
|---|---|---|
| Many-to-many relationships | Not needed for the models this library serves. A many-to-many relationship can be declared, but filtering through it is refused. | Model a bridge table with two one-to-many relationships. |
| DirectQuery and Dual storage modes | All data is imported into Polars, so every table behaves as Import. | Load the table from the database with `sources.Database`. |
| Field parameters | A report-layer feature. | Let the app switch between measures or columns. |
| DAX user-defined functions (`DEFINE FUNCTION`) | Not needed. | Write a Python function that returns an expression. |

## Set aside for now

These could come back later if a report needs them.

| Feature | Status |
|---|---|
| Calculation groups and `SELECTEDMEASURE` | Pushed out. `SELECTEDMEASURE` and its family raise `NotSupportedError` in DAX text, and importing a model with a calculation group raises it too (skip that table with `skip_tables`). |
| Row-level security, `USERPRINCIPALNAME`, `USERNAME` | On the backburner. Imported roles are listed in the import notes but not applied, so queries see all rows. Handle access in the app, for example by adding a filter on the user's rows to every query. |

## In progress

| Feature | Status |
|---|---|
| Visual calculations | Being designed: how they would run over query results and report visuals. |

## Known limits

| Area | Where it stands |
|---|---|
| Speed of per-row table calculated columns | A calculated column that builds a table for each row, such as `SUMMARIZECOLUMNS` inside `CALCULATETABLE` or `CONCATENATEX(SUMMARIZE(RELATEDTABLE(...)), ...)`, is built once for all rows where that gives the same answer (PR #21): about 1 s for 3,000 rows and 1 to 3 s for 10,000 made-up rows. Shapes outside that fast path still run row by row: relationships that filter both ways, `ALLSELECTED`, `ISINSCOPE`, `EARLIER`, `RAND`, variables that depend on the row, and `SUMMARIZE` with more than one path to the looked-up rows. Those, and much larger tables, can still be slow. The next step would be to widen the fast path to two-way relationships and to compute `CONCATENATEX` per group with a Polars `group_by` instead of a Python loop. `benchmarks/calc_columns.py` measures it. |
| Spelling of text that differs only by case | Handled like Power BI: each column keeps the first spelling in its row order (see [Building a model](building-a-model.md#text-that-differs-only-by-case)). This matches Power BI as long as rows arrive in the order Power BI loads them. `Model(text_spellings="refuse")` refuses instead, for sources where that order isn't stable. `MINX` and `MAXX` over computed text that differs only by case are still refused, since Power BI's pick there depends on its query plan. |
