"""Time calculated columns at model load on made-up data shaped like a clinic model.

Each column below mirrors a shape that was slow on a real model: RELATEDTABLE per row,
CALCULATE over a lookup table the home table can't filter, and a per-row
SUMMARIZECOLUMNS inside CALCULATETABLE. Run:

    python benchmarks/calc_columns.py --patients 3000
"""

from __future__ import annotations

import argparse
import datetime as dt
import random
import time

import polars as pl

import pythonic_dax as pdax


def build(patients: int, seed: int = 7) -> tuple[pdax.Model, dict[str, str]]:
    rng = random.Random(seed)
    model = pdax.Model()
    accts = list(range(1, patients + 1))
    first = ["Ana", "Ben", "Cleo", "Dev", "Eli", "Fay", "Gus", "Hal"]
    last = ["Ng", "Ortiz", "Park", "Quinn", "Reyes", "Shah"]
    model.add_table(
        "Patients",
        pl.DataFrame(
            {
                "PAT_ACCT": accts,
                "FIRST_NAME": [rng.choice(first) for _ in accts],
                "LAST_NAME": [rng.choice(last) for _ in accts],
            }
        ),
    )
    emp = list(range(1, 41))
    model.add_table(
        "Employees",
        pl.DataFrame(
            {
                "EMP_ID": emp,
                "EMP_FIRST": [rng.choice(first) for _ in emp],
                "EMP_LAST": [rng.choice(last) for _ in emp],
            }
        ),
    )
    plans = [f"Plan {i}" for i in range(60)] + ["Self Pay"]
    model.add_table("Insurance", pl.DataFrame({"insid": range(len(plans)), "INS_PLAN": plans}))
    invoices = patients * 3
    start = dt.date(2023, 1, 1)
    model.add_table(
        "Invoices",
        pl.DataFrame(
            {
                "invoiceid": range(1, invoices + 1),
                "acctid": [rng.choice(accts) for _ in range(invoices)],
                "day": [start + dt.timedelta(days=rng.randrange(700)) for _ in range(invoices)],
                "emp": [rng.choice(emp + emp[:5]) for _ in range(invoices)],
            }
        ),
    )
    lines = invoices * 2
    model.add_table(
        "Transactions",
        pl.DataFrame(
            {
                "INV": [rng.randrange(1, invoices + 1) for _ in range(lines)],
                "INS_ID": [rng.randrange(len(plans)) for _ in range(lines)],
                "BILLING_CODE": [rng.choice(["EXAM", "LENS", "SELF PAY"]) for _ in range(lines)],
            }
        ),
    )
    orders = patients
    model.add_table(
        "CL Orders",
        pl.DataFrame(
            {
                "ORDER_ID": range(1, orders + 1),
                "PAT_ACCT": [rng.choice(accts) for _ in range(orders)],
            }
        ),
    )
    words = ["called", "texted", "emailed", "left vm", "picked up", "notified"]
    log = orders * 3
    model.add_table(
        "CL Orders Log",
        pl.DataFrame(
            {
                "ORDER_ID": [rng.randrange(1, orders + 1) for _ in range(log)],
                "NOTES": [
                    f"pt {rng.choice([*words, 'n/a', 'ordered', 'shipped'])} today"
                    for _ in range(log)
                ],
            }
        ),
    )
    model.add_table(
        "Keywords",
        pl.DataFrame({"ID": range(1, len(words) + 1), "Keyword": words}),
    )
    t = {x.name: x for x in model.tables}
    model.add_relationship(t["Invoices"]["acctid"], t["Patients"]["PAT_ACCT"])
    model.add_relationship(t["Invoices"]["emp"], t["Employees"]["EMP_ID"])
    model.add_relationship(t["Transactions"]["INV"], t["Invoices"]["invoiceid"])
    model.add_relationship(t["Transactions"]["INS_ID"], t["Insurance"]["insid"])
    model.add_relationship(t["CL Orders"]["PAT_ACCT"], t["Patients"]["PAT_ACCT"])
    model.add_relationship(t["CL Orders Log"]["ORDER_ID"], t["CL Orders"]["ORDER_ID"])

    keywords = "\n".join(
        f"VAR K{i} = CALCULATE(SELECTEDVALUE(Keywords[Keyword]), Keywords[ID] = {i})"
        for i in range(1, 11)
    )
    flag = " ||\n".join(
        f"(CONTAINSSTRING('CL Orders Log'[NOTES], K{i}) && NOT ISBLANK(K{i}))" for i in range(1, 11)
    )
    columns = {
        "Transactions[_Insurance]": "RELATED(Insurance[INS_PLAN])",
        "Patients[_Full Name]": 'Patients[FIRST_NAME] & " " & Patients[LAST_NAME]',
        "Employees[_Full Name]": (
            'VAR FullName = Employees[EMP_FIRST] & " " & Employees[EMP_LAST] '
            'RETURN IF(NOT COUNTROWS(RELATEDTABLE(Invoices)), "Unknown", FullName)'
        ),
        "Invoices[_Insurances]": """
            VAR SummaryTable = CALCULATETABLE(
                SUMMARIZE(RELATEDTABLE(Transactions), Transactions[_Insurance]),
                NOT ISBLANK(Transactions[_Insurance]))
            RETURN CONCATENATEX(SummaryTable, Transactions[_Insurance], " | ",
                                Transactions[_Insurance], ASC)""",
        "Patients[_Invoice Count]": "COUNTROWS(RELATEDTABLE(Invoices))",
        "CL Orders Log[_Notified Flag]": f"{keywords}\nVAR Result = {flag}\nRETURN Result",
        "Patients[_Latest Insurance]": """
            VAR SelfPayCodes = { "SELF PAY" }
            VAR LatestInsurancesByPatient =
                CALCULATETABLE(
                    SUMMARIZECOLUMNS(
                        Patients[PAT_ACCT],
                        Invoices[invoiceid],
                        "@MaxDate", MAX(Invoices[day]),
                        "@MaxInsurance",
                            CALCULATE(MAX(Transactions[_Insurance]),
                                      NOT Transactions[BILLING_CODE] IN SelfPayCodes)),
                    NOT ISBLANK(Patients[PAT_ACCT]))
            RETURN MAXX(FILTER(LatestInsurancesByPatient, NOT ISBLANK([@MaxInsurance])),
                        [@MaxInsurance])""",
    }
    return model, columns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patients", type=int, default=3000)
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    model, columns = build(args.patients)
    for label, formula in columns.items():
        if args.only and args.only not in label and label != "Transactions[_Insurance]":
            continue
        table, name = label[:-1].split("[")
        began = time.perf_counter()
        model.add_column(table, name, model.parse_dax(formula, table=table))
        print(f"{label:34} {time.perf_counter() - began:8.2f} s")


if __name__ == "__main__":
    main()
