"""Shared helpers for the non-DP baselines (CTGAN, GReaT).

Mirrors the pipeline: same tables and schema (configs/), same validity rules as
generation/generate.py (_is_valid_record/_check_record), same number of synthetic
records (num_samples = "train"). Synthetic files are written in the pipeline format in
data/synthetics/, ready for validation.py.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SYN_DIR = PROJECT_ROOT / "data" / "synthetics"
OUT_DIR = PROJECT_ROOT / "data" / "baselines"
DATASETS = ["adult", "buddy", "cardio", "credit"]
SEEDS = [0, 1, 2]
REF_MODEL = "Qwen2.5-0.5B-Instruct"
MISSING = "(missing)"
_NULLS = {"nan", "none", "null", "na", "n/a", ""}
_TYPES = {"int": int, "float": float, "str": str}


class Task:
    pass


def _is_null(v):
    if v is None:
        return True
    if isinstance(v, float) and np.isnan(v):
        return True
    return isinstance(v, str) and v.strip().lower() in _NULLS


def load_task(ds):
    cfg_path = PROJECT_ROOT / "configs" / f"{REF_MODEL}_{ds}.json"
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    fields = config["dataset"]["fields"]
    base = config["dataset"]["name"].split("/")[-1]
    raw = json.loads(
        (PROJECT_ROOT / "data" / "datasets" / f"{base}_train.json").read_text(encoding="utf-8")
    )
    t = Task()
    t.ds, t.config, t.fields = ds, config, fields
    t.types = {k: _TYPES[v["type"]] for k, v in fields.items()}
    t.nullable = {k for k, v in fields.items() if v["nullable"]}
    t.cols = list(fields)
    df = pd.DataFrame(raw)[t.cols]
    for c, ty in t.types.items():
        if ty is str:
            df[c] = [None if _is_null(v) else str(v) for v in df[c]]
        else:
            df[c] = df[c].astype(ty)
    t.train = df.reset_index(drop=True)
    t.n = len(df)
    t.stats = {}
    for c, ty in t.types.items():
        col = df[c].dropna()
        if ty is str:
            t.stats[c] = {"categories": set(col.unique())}
        else:
            rng = fields[c]["range"]
            t.stats[c] = {"range": tuple(rng) if len(rng) == 2 else (col.min(), col.max())}
    t.train_sigs = {_sig(t, r) for r in df.to_dict("records")}
    return t


def _sig(t, rec):
    return tuple(str(rec.get(c)) for c in t.cols)


def prepare_train(t):
    """Training table for the baselines: nulls of nullable categorical columns
    become an explicit token (the libraries do not accept missing values)."""
    df = t.train.copy()
    for c in t.nullable:
        df[c] = df[c].fillna(MISSING)
    return df


def cast_record(t, row):
    out = {}
    for c in t.cols:
        v = row.get(c)
        ty = t.types[c]
        try:
            if v is None or (isinstance(v, float) and np.isnan(v)):
                out[c] = None
            elif ty is int:
                out[c] = int(round(float(v)))
            elif ty is float:
                out[c] = float(v)
            else:
                if isinstance(v, float) and v.is_integer():
                    v = int(v)
                v = str(v)
                out[c] = None if v == MISSING else v
        except (TypeError, ValueError, OverflowError):
            out[c] = v
    return out


def _is_valid_record(t, rec):
    for c, ty in t.types.items():
        v = rec.get(c)
        if c in t.nullable:
            if v is not None and not isinstance(v, ty):
                return False
            continue
        if v is None or (isinstance(v, str) and not v.strip()):
            return False
        if not isinstance(v, ty) or isinstance(v, bool):
            return False
    return True


def check_record(t, rec, seen):
    if not _is_valid_record(t, rec):
        return "schema_invalid"
    sig = _sig(t, rec)
    if sig in t.train_sigs:
        return "duplicate_original"
    if sig in seen:
        return "duplicate_synthetic"
    for c, ty in t.types.items():
        v = rec[c]
        if v is None:
            continue
        if ty is str:
            if v not in t.stats[c]["categories"]:
                return "categorical_out_of_domain"
        else:
            lo, hi = t.stats[c]["range"]
            if not (lo <= v <= hi):
                return "numerical_out_of_range"
    return None


def collect(t, draw, max_draw_factor=20):
    """Draw until t.n valid, unique synthetic records (same rules as the pipeline:
    filter_synthetic_duplicates = true, filter_original_duplicates = true)."""
    records, discarded, seen = [], [], set()
    drawn = 0
    while len(records) < t.n and drawn < max_draw_factor * t.n:
        m = int(min(max((t.n - len(records)) * 1.2 + 100, 256), 20000))
        batch = draw(m)
        drawn += m
        for row in batch.to_dict("records"):
            rec = cast_record(t, row)
            reason = check_record(t, rec, seen)
            if reason is None:
                records.append(rec)
                seen.add(_sig(t, rec))
                if len(records) == t.n:
                    break
            else:
                discarded.append({"reason": reason, "record": json.dumps(rec, ensure_ascii=False)})
        print(f"  valid={len(records)}/{t.n} discarded={len(discarded)}", flush=True)
    return records, discarded


def save_synthetic(t, name, seed, records, discarded, hyperparameters):
    """Write the synthetic file in the pipeline format (data/synthetics/<name>_<ds>_s<seed>_synthetic.json);
    validation.py reads it with the config stem <name>_<ds>_s<seed>."""
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads(json.dumps(t.config))
    config["model"] = {"name": name, "source": "baseline"}
    config["baseline"] = {**hyperparameters, "seed": seed}
    path = SYN_DIR / f"{name}_{t.ds}_s{seed}_synthetic.json"
    path.write_text(
        json.dumps(
            {"config": config, "derived": {}, "records": records, "discarded": discarded, "metrics": {}},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"  saved {path}", flush=True)


def write_summary(name, rows):
    """rows: list of (dataset, seed, n_records, discarded). Generation statistics
    (acceptance rate and discards by reason) per run and mean/std over the runs."""
    flat = []
    for ds, seed, n_rec, discarded in rows:
        n_dis = len(discarded)
        d = {"model": name, "dataset": ds, "seed": seed, "records": n_rec, "discarded": n_dis}
        d["acceptance"] = n_rec / (n_rec + n_dis) if (n_rec + n_dis) else None
        for reason, k in Counter(x["reason"] for x in discarded).items():
            d[f"discarded_{reason}"] = k
        flat.append(d)
    df = pd.DataFrame(flat).fillna(0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / f"{name}_runs.csv", index=False)
    num = df.select_dtypes("number").columns.drop("seed")
    g = df.groupby(["model", "dataset"])[list(num)]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).reset_index()
    out.to_csv(OUT_DIR / f"{name}_summary.csv", index=False)
