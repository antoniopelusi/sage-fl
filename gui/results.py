# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json
from itertools import pairwise
from pathlib import Path

from .configs import ROOT


def _get(d, *keys):
    """
    Return the value at a nested key path, or None if missing.

    Descends through the dicts one key at a time, returning None as soon as a level is
    not a dict.
    """
    for key in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(key)
    return d


def _avg(*values):
    """
    Return the rounded mean of the non-None values, or None if there are none.

    Filters out None entries and averages the rest, rounding to 6 decimals.
    """
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 6) if vals else None


def _rating(value):
    """
    Return a rating clamped to the 0-100 range.

    Returns None for None; otherwise clamps between 0.0 and 100.0 and rounds to 2 decimals.
    """
    return None if value is None else round(min(max(value, 0.0), 100.0), 2)


_SCALE = ((0.0, (201, 138, 138)), (50.0, (214, 179, 106)), (100.0, (143, 184, 154)))


def rating_color(value):
    """
    Return the CSS rgb color for a 0-100 rating, or None if not numeric.

    Clamps the value and linearly interpolates between the colors of `_SCALE` stops.
    """
    if not isinstance(value, (int, float)):
        return None
    value = min(max(float(value), 0.0), 100.0)
    for (lo, a), (hi, b) in pairwise(_SCALE):
        if value <= hi:
            t = (value - lo) / (hi - lo)
            red, green, blue = (round(x + (y - x) * t) for x, y in zip(a, b))
            return f"rgb({red}, {green}, {blue})"
    return None


def _duration(seconds):
    """
    Return a duration in seconds as a short human-readable string.

    Returns None for None; otherwise rounds the seconds and formats them as "Xh YYm ZZs",
    "Xm ZZs" or "Zs", dropping the leading zero units.
    """
    if seconds is None:
        return None
    total = round(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def synthetic_path(name):
    """
    Return the path of the synthetic JSON file for a config name.

    Builds `data/synthetics/<stem>_synthetic.json` under `ROOT` from the config file stem.
    """
    return ROOT / "data" / "synthetics" / f"{Path(name).stem}_synthetic.json"


def fmt(value):
    """
    Return a value formatted for display.

    Gives "n/a" for None, 4 significant digits for floats and `str` for anything else.
    """
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def read_results(name):
    """
    Return the ratings and details summarized from a run's synthetic file.

    Loads the JSON file given by `synthetic_path` and passes it to `summarize`.
    """
    path = synthetic_path(name)
    return summarize(json.loads(path.read_text(encoding="utf-8")))


def summarize(raw):
    """
    Return the (ratings, details) lists summarizing a synthetic-data result.

    Ratings are reliability (valid share of attempts), fidelity (1 - TVD), utility (TSTR/TRTR
    ratio), privacy (MIA AUC distance from 0.5), achieved epsilon and time. Details are the
    raw record counts and metrics, with None for missing values.
    """
    m = raw.get("metrics") or {}
    valid = len(raw.get("records") or [])
    discarded = len(raw.get("discarded") or [])

    attempts = valid + discarded
    reliability = _rating(100.0 * valid / attempts) if attempts else None

    tvd = _get(m, "fidelity", "tvd", "total")
    tstr = _avg(
        *(_get(m, "utility", f"tstr_{k}", "mean") for k in ("tree", "lr", "rf", "mlp"))
    )
    trtr = _avg(
        *(_get(m, "utility", f"trtr_{k}", "mean") for k in ("tree", "lr", "rf", "mlp"))
    )
    auc = _get(m, "privacy", "dcr_mia", "auc")

    fidelity = _rating(100.0 * (1.0 - tvd)) if tvd is not None else None
    utility = round(100.0 * tstr / trtr, 2) if tstr is not None and trtr else None
    privacy = _rating(100.0 * (1.0 - 2.0 * abs(auc - 0.5))) if auc is not None else None
    epsilon = _get(raw, "derived", "epsilon_achieved")
    ratings = [
        ("Reliability", reliability),
        ("Fidelity", fidelity),
        ("Utility", utility),
        ("Privacy", privacy),
        ("Eps. achieved", "off" if epsilon is None else f"{epsilon:.4g}"),
        ("Time", _duration(_get(raw, "timing", "seconds"))),
    ]
    details = [
        ("Valid records", valid),
        ("Discarded records", discarded),
        ("TSTR score (mean)", tstr),
        ("TRTR score (mean)", trtr),
        ("TVD (numerical)", _get(m, "fidelity", "tvd", "numerical")),
        ("TVD (categorical)", _get(m, "fidelity", "tvd", "categorical")),
        ("TVD (total)", tvd),
        ("Correlation error (max)", _get(m, "fidelity", "correlation", "max_error")),
        ("DCR ratio", _get(m, "privacy", "dcr_ratio")),
        ("Quasi-identifiers (train)", _get(m, "privacy", "qi_count_train")),
        ("Quasi-identifiers (synthetic)", _get(m, "privacy", "qi_count_synt")),
        ("Duplicates (original)", _get(m, "privacy", "dup_orig_count")),
        ("Duplicates (synthetic)", _get(m, "privacy", "dup_synt_count")),
        ("MIA AUC", auc),
    ]
    return ratings, details


def run_artifacts(name, text):
    """
    Return the paths of the files and directories produced by a run.

    Reads the dataset name from the config text and lists its train/test CSVs and JSON, the
    adapter directory, and the synthetic JSON and CSV files.
    """
    config = json.loads(text)
    dataset = str(config["dataset"]["name"]).split("/")[-1]
    data = ROOT / "data"
    return [
        data / "datasets" / f"{dataset}_train.csv",
        data / "datasets" / f"{dataset}_test.csv",
        data / "datasets" / f"{dataset}.json",
        data / "adapters" / f"{Path(name).stem}_adapter",
        synthetic_path(name),
        synthetic_path(name).with_suffix(".csv"),
    ]
