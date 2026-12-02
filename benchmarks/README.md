# Benchmarks

`bench.py` times typical report visuals (cards, charts, a product table with prior-year
measures, a year-to-date matrix, a 2,000-row customer table) on the demo's model with a
made-up Sales table of any size:

```
python benchmarks/bench.py --rows 1000000
python benchmarks/bench.py --rows 10000000 --repeat 2   # warm: caches kept between queries
python benchmarks/bench.py --rows 10000000 --slicer      # with Region = West selected
```

Results on a 4-core cloud machine (2026-11-21, Polars 2.1, Python 3.13):

| Sales rows | Before Phase 9 (slowest visual) | Phase 9, cold | Phase 9, warm |
|---|---|---|---|
| 100,000 | 20.6 s | 0.07 s | 0.07 s |
| 1,000,000 | (minutes) | 0.12 s | 0.12 s |
| 10,000,000 | (hours) | 0.83 s | 0.89 s |

"Cold" runs each visual once on a fresh model; "warm" is the best of two runs, as when
a report page reruns with the same model.

## Calculated columns

`calc_columns.py` times calculated columns at model load on made-up clinic-shaped data
(patients, invoices, transaction lines, a keyword lookup table):

```
python benchmarks/calc_columns.py --patients 3000
python benchmarks/calc_columns.py --patients 10000 --only "Latest"
```

Results with 3,000 patients (9,000 invoices, 18,000 lines) on a 4-core cloud machine
(2026-12-02):

| Column shape | Before | After |
|---|---|---|
| `RELATED(Insurance[INS_PLAN])` on lines | 1.2 s | 0.08 s |
| `COUNTROWS(RELATEDTABLE(Invoices))` on patients | ~7 s | 0.02 s |
| 10 `CALCULATE(SELECTEDVALUE(...))` keyword variables + `CONTAINSSTRING` on 9,000 log rows | ~5 min (est.) | 0.7 s |
| `SUMMARIZE(RELATEDTABLE(...))` + `CONCATENATEX` on invoices | ~2 min (est.) | 0.9 s |
| Per-row `SUMMARIZECOLUMNS(Patients[...], Invoices[...], ...)` in `CALCULATETABLE` | didn't finish | 0.4 s |

With 10,000 patients the last two take 3.0 s and 1.2 s, and the keyword flag 2.5 s.

The per-row table shapes are built once for all rows, grouped also by the home table's
columns, and then cut per row. This is used only when it gives the same answer as the
row-by-row path: one-way relationships, no `ALLSELECTED`/`ISINSCOPE`/`EARLIER`/`RAND`,
and no other path from the summarized table to the rows the home row looks up.
