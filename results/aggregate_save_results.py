# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import csv

_COLUMNS = [
    "model",
    "dataset",
    "epsilon",
    "time_seconds",
    "total_attempts",
    "discarded_count",
    "discarded_pct",
    "fidelity_rating",
    "utility_rating",
    "privacy_rating",
    "avg_rating",
    "tvd_numerical",
    "tvd_categorical",
    "tvd_total",
    "corr_max_error",
    "corr_total_error",
    "corr_worst_pair",
    "tstr_metric_name",
    "tstr_tree_mean",
    "tstr_tree_std",
    "tstr_lr_mean",
    "tstr_lr_std",
    "tstr_rf_mean",
    "tstr_rf_std",
    "tstr_mlp_mean",
    "tstr_mlp_std",
    "tstr_avg_mean",
    "trtr_tree_mean",
    "trtr_tree_std",
    "trtr_lr_mean",
    "trtr_lr_std",
    "trtr_rf_mean",
    "trtr_rf_std",
    "trtr_mlp_mean",
    "trtr_mlp_std",
    "trtr_avg_mean",
    "dcr_mean_synt_to_train",
    "dcr_train_mean",
    "dcr_ratio",
    "qi_count_train",
    "qi_count_synt",
    "dup_orig_count",
    "dup_synt_count",
    "mia_auc",
    "mia_accuracy",
    "mia_tpr_at_fpr_01",
    "mia_tpr_at_fpr_1",
    "mia_num_auc",
    "mia_num_accuracy",
    "mia_num_tpr_at_fpr_01",
    "mia_num_tpr_at_fpr_1",
    "mia_cat_auc",
    "mia_cat_accuracy",
    "mia_cat_tpr_at_fpr_01",
    "mia_cat_tpr_at_fpr_1",
]


def run(ctx):
    """
    Run the save stage of the results aggregation.

    Writes the CSV and logs the generated plots, printing start and completion banners.
    """
    print("===========================| SaveResults started...\n")

    _write_csv(ctx)
    _log_plots(ctx)

    print("\n===========================| SaveResults completed.")


def _write_csv(ctx):
    """
    Write the aggregated rows to the results CSV file.

    Writes `ctx.rows` to `ctx.output_file` with a `_COLUMNS` header (extra keys ignored),
    then prints the row count and any skipped files.
    """
    with ctx.output_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ctx.rows)

    print(f"  {'saved':<16}: {ctx.output_file.name}  ({len(ctx.rows)} rows)")
    if ctx.skipped:
        print(f"  {'skipped':<16}: {', '.join(ctx.skipped)}")


def _log_plots(ctx):
    """
    Print the plots directory and the names of the SVG plots found in it.

    Lists `*.svg` files in `ctx.plots_dir` in sorted order; nothing is written.
    """
    print(f"  {'plots_dir':<16}: {ctx.plots_dir}")
    plots = list(ctx.plots_dir.glob("*.svg"))
    for plot in sorted(plots):
        print(f"  {'saved':<16}: {plot.name}")
