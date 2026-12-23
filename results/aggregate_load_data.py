# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json
import sys

import pandas as pd

from ._common import get as _get
from ._common import identity


def run(ctx):
    """
    Run the data-loading stage of the results aggregation.

    Loads the synthetic files into `ctx` via `_load_synthetic_files`, printing start and
    completion banners.
    """
    print("===========================| LoadData started...\n")

    _load_synthetic_files(ctx)

    print("\n===========================| LoadData completed.")


def _load_synthetic_files(ctx):
    """
    Load every synthetic JSON file into rows on the context.

    Parses each sorted `*.json` file in `ctx.synthetics_dir` into `ctx.rows`, recording
    unreadable files in `ctx.skipped` with a warning. Raises FileNotFoundError if no row
    was loaded, otherwise sorts the rows and builds `ctx.metrics_df`.
    """
    ctx.rows = []
    ctx.skipped = []

    for path in sorted(ctx.synthetics_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            run = identity(raw)
            ctx.rows.append(_parse_file(raw, run))
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            ArithmeticError,
        ) as exc:
            ctx.skipped.append(path.name)
            print(f"  {'warning':<16}: skipping {path.name}: {exc}", file=sys.stderr)

    if not ctx.rows:
        raise FileNotFoundError("No synthetic files found or matched.")

    ctx.rows.sort(key=_sort_key)
    ctx.metrics_df = pd.DataFrame(ctx.rows)

    print(f"  {'loaded':<16}: {len(ctx.rows)} rows")
    if ctx.skipped:
        print(f"  {'skipped':<16}: {len(ctx.skipped)} files")


def _parse_file(raw, run):
    """
    Build the flat metrics row for one synthetic file.

    Reads the metrics, records and discarded entries, then computes the discard stats and
    the fidelity (1 - TVD), utility (TSTR/TRTR ratio), privacy (MIA AUC distance from 0.5)
    and average ratings. Duplicate counts come from metrics, falling back to the discarded
    reasons when that duplicate filter is enabled and, for synthetic duplicates with the
    filter disabled, to a count over the records. The epsilon label is the ICL tag, the
    epsilon value or "no_dp".
    """
    m = raw.get("metrics") or {}
    records = raw.get("records") or []
    discarded = raw.get("discarded") or []

    total_attempts = len(records) + len(discarded)
    discarded_count = len(discarded)
    discarded_pct = (
        round(100.0 * discarded_count / total_attempts, 4)
        if total_attempts > 0
        else None
    )

    tstr_means = [
        _get(m, "utility", "tstr_tree", "mean"),
        _get(m, "utility", "tstr_lr", "mean"),
        _get(m, "utility", "tstr_rf", "mean"),
        _get(m, "utility", "tstr_mlp", "mean"),
    ]
    trtr_means = [
        _get(m, "utility", "trtr_tree", "mean"),
        _get(m, "utility", "trtr_lr", "mean"),
        _get(m, "utility", "trtr_rf", "mean"),
        _get(m, "utility", "trtr_mlp", "mean"),
    ]

    tvd_total = _get(m, "fidelity", "tvd", "total")
    mia_auc = _get(m, "privacy", "dcr_mia", "auc")
    tstr_avg = _avg(*tstr_means)
    trtr_avg = _avg(*trtr_means)

    fidelity_rating = (
        _clip_rating(100.0 * (1.0 - tvd_total)) if tvd_total is not None else None
    )
    utility_rating = (
        round(100.0 * tstr_avg / trtr_avg, 2)
        if tstr_avg is not None and trtr_avg
        else None
    )
    privacy_rating = (
        _clip_rating(100.0 * (1.0 - 2.0 * abs(mia_auc - 0.5)))
        if mia_auc is not None
        else None
    )
    avg_rating = _avg(fidelity_rating, utility_rating, privacy_rating)
    if avg_rating is not None:
        avg_rating = round(avg_rating, 2)

    epsilon_label = run["icl"] or run["epsilon"] or "no_dp"

    return {
        "model": run["model"],
        "dataset": run["dataset"],
        "epsilon": epsilon_label,
        "time_seconds": _get(raw, "timing", "seconds"),
        "total_attempts": total_attempts,
        "discarded_count": discarded_count,
        "discarded_pct": discarded_pct,
        "fidelity_rating": fidelity_rating,
        "utility_rating": utility_rating,
        "privacy_rating": privacy_rating,
        "avg_rating": avg_rating,
        "tvd_numerical": _get(m, "fidelity", "tvd", "numerical"),
        "tvd_categorical": _get(m, "fidelity", "tvd", "categorical"),
        "tvd_total": _get(m, "fidelity", "tvd", "total"),
        "corr_max_error": _get(m, "fidelity", "correlation", "max_error"),
        "corr_total_error": _get(m, "fidelity", "correlation", "total_error"),
        "corr_worst_pair": " <-> ".join(
            str(v) for v in (_get(m, "fidelity", "correlation", "worst_pair") or [])
        )
        or None,
        "tstr_metric_name": _get(m, "utility", "metric_name"),
        "tstr_tree_mean": tstr_means[0],
        "tstr_tree_std": _get(m, "utility", "tstr_tree", "std"),
        "tstr_lr_mean": tstr_means[1],
        "tstr_lr_std": _get(m, "utility", "tstr_lr", "std"),
        "tstr_rf_mean": tstr_means[2],
        "tstr_rf_std": _get(m, "utility", "tstr_rf", "std"),
        "tstr_mlp_mean": tstr_means[3],
        "tstr_mlp_std": _get(m, "utility", "tstr_mlp", "std"),
        "tstr_avg_mean": _avg(*tstr_means),
        "trtr_tree_mean": trtr_means[0],
        "trtr_tree_std": _get(m, "utility", "trtr_tree", "std"),
        "trtr_lr_mean": trtr_means[1],
        "trtr_lr_std": _get(m, "utility", "trtr_lr", "std"),
        "trtr_rf_mean": trtr_means[2],
        "trtr_rf_std": _get(m, "utility", "trtr_rf", "std"),
        "trtr_mlp_mean": trtr_means[3],
        "trtr_mlp_std": _get(m, "utility", "trtr_mlp", "std"),
        "trtr_avg_mean": _avg(*trtr_means),
        "dcr_mean_synt_to_train": _get(m, "privacy", "dcr_mean_synt_to_train"),
        "dcr_train_mean": _get(m, "privacy", "dcr_train_mean"),
        "dcr_ratio": _get(m, "privacy", "dcr_ratio"),
        "qi_count_train": _get(m, "privacy", "qi_count_train"),
        "qi_count_synt": _get(m, "privacy", "qi_count_synt"),
        "dup_orig_count": _get(m, "privacy", "dup_orig_count")
        if _get(m, "privacy", "dup_orig_count") is not None
        else (
            sum(1 for d in discarded if d.get("reason") == "duplicate_original")
            if (raw.get("config") or {})
            .get("generation", {})
            .get("filter_original_duplicates")
            else None
        ),
        "dup_synt_count": _get(m, "privacy", "dup_synt_count")
        if _get(m, "privacy", "dup_synt_count") is not None
        else (
            sum(1 for d in discarded if d.get("reason") == "duplicate_synthetic")
            if (raw.get("config") or {})
            .get("generation", {})
            .get("filter_synthetic_duplicates", True)
            else (
                len(records)
                - len({tuple(str(r.get(k)) for k in sorted(r.keys())) for r in records})
            )
            if records
            else None
        ),
        "mia_auc": _get(m, "privacy", "dcr_mia", "auc"),
        "mia_accuracy": _get(m, "privacy", "dcr_mia", "accuracy"),
        "mia_tpr_at_fpr_01": _get(m, "privacy", "dcr_mia", "tpr_at_fpr_01"),
        "mia_tpr_at_fpr_1": _get(m, "privacy", "dcr_mia", "tpr_at_fpr_1"),
        "mia_num_auc": _get(m, "privacy", "dcr_mia_num", "auc"),
        "mia_num_accuracy": _get(m, "privacy", "dcr_mia_num", "accuracy"),
        "mia_num_tpr_at_fpr_01": _get(m, "privacy", "dcr_mia_num", "tpr_at_fpr_01"),
        "mia_num_tpr_at_fpr_1": _get(m, "privacy", "dcr_mia_num", "tpr_at_fpr_1"),
        "mia_cat_auc": _get(m, "privacy", "dcr_mia_cat", "auc"),
        "mia_cat_accuracy": _get(m, "privacy", "dcr_mia_cat", "accuracy"),
        "mia_cat_tpr_at_fpr_01": _get(m, "privacy", "dcr_mia_cat", "tpr_at_fpr_01"),
        "mia_cat_tpr_at_fpr_1": _get(m, "privacy", "dcr_mia_cat", "tpr_at_fpr_1"),
    }


def _sort_key(row):
    """
    Return the sort key that orders result rows.

    Orders by dataset, then model, then epsilon: ICL labels first, then "no_dp", then
    numeric epsilons from largest to smallest.
    """
    eps = row["epsilon"]
    if eps.startswith("icl"):
        eps_sort = (0, eps)
    elif eps == "no_dp":
        eps_sort = (1, 0.0)
    else:
        eps_sort = (2, -float(eps))
    return (row["dataset"], row["model"], eps_sort)


def _clip_rating(value):
    """
    Return a rating clamped to the 0-100 range.

    Clamps the value between 0.0 and 100.0 and rounds it to 2 decimals.
    """
    return round(min(max(value, 0.0), 100.0), 2)


def _avg(*values):
    """
    Return the rounded mean of the non-None values, or None if there are none.

    Filters out None entries and averages the rest, rounding to 6 decimals.
    """
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 6) if vals else None
