# TEMPORARY check: every fixedgoals synthetic must have exactly PER_GOAL records per train goal.
# Usage (from repo root): .venv/bin/python fixedgoals_check.py
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PER_GOAL = 10
SHOW = 5  # max offending goals printed per problem

ok_all = True
configs = sorted((ROOT / "configs").glob("fixedgoals+*.json"))
print(f"Found {len(configs)} fixedgoals configs\n")

for cfg_path in configs:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    ds_base = cfg["dataset"]["name"].split("/")[-1]
    train_csv = ROOT / "data" / "datasets" / f"{ds_base}_train.csv"
    syn_csv = ROOT / "data" / "synthetics" / f"{cfg_path.stem}_synthetic.csv"
    print(f"== {cfg_path.stem}")

    if not syn_csv.exists():
        print("   MISSING synthetic csv\n")
        ok_all = False
        continue

    train_goals = set(
        pd.read_csv(train_csv, dtype=object, keep_default_na=False)["goal"]
    )
    syn = pd.read_csv(syn_csv, dtype=object, keep_default_na=False)
    counts = syn["goal"].value_counts()
    expected_total = len(train_goals) * PER_GOAL

    missing = sorted(train_goals - set(counts.index))
    unexpected = sorted(set(counts.index) - train_goals)
    wrong = counts[counts.index.isin(train_goals) & (counts != PER_GOAL)]
    dup_rows = int(syn.duplicated().sum())

    problems = []
    if len(syn) != expected_total:
        problems.append(f"total {len(syn)} != expected {expected_total}")
    if missing:
        problems.append(f"{len(missing)} train goals with 0 records, e.g. {missing[:SHOW]}")
    if unexpected:
        problems.append(f"{len(unexpected)} goals not in train, e.g. {unexpected[:SHOW]}")
    if len(wrong):
        problems.append(
            f"{len(wrong)} goals with count != {PER_GOAL}, e.g. "
            f"{dict(list(wrong.items())[:SHOW])}"
        )
    if dup_rows:
        problems.append(f"{dup_rows} fully duplicated rows")
    if syn.isna().any().any():
        problems.append("null values present")

    print(f"   train goals : {len(train_goals)}")
    print(f"   records     : {len(syn)} (expected {expected_total})")
    if counts.empty:
        print("   per-goal    : n/a")
    else:
        print(f"   per-goal    : min={counts.min()} max={counts.max()}")
    if problems:
        ok_all = False
        for p in problems:
            print(f"   FAIL: {p}")
    else:
        print("   OK")
    print()

print("ALL OK" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
