# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import pandas as pd

from ._plot import (
    C_PRIMARY,
    C_QUATERNARY,
    C_SECONDARY,
    C_TERTIARY,
    apply_style,
    line_plot_with_errorbands,
    make_figure,
    save_plot,
)


def run(ctx):
    """
    Run the utility plotting step for the current pair.

    Applies the plot style, then saves the TSTR utility plot from ctx.metrics_df.
    """
    print("===========================| Utility started...\n")

    apply_style()
    _plot_utility(ctx)

    print("\n===========================| Utility completed.")


def _plot_utility(ctx):
    """
    Plot and save the TSTR utility across runs with standard deviation bands.

    Skips the plot if ctx.metrics_df is missing, empty, or has no tstr_tree_mean values. Otherwise
    takes the metric name from the first non-null tstr_metric_name and plots the mean score of
    the four models (Decision Tree, Logistic / Ridge, Random Forest, MLP). Adds a horizontal line
    per model from ctx.trtr_row when available and saves utility.svg.
    """
    df = ctx.metrics_df
    if df is None or df.empty or df["tstr_tree_mean"].isna().all():
        print(f"  {'utility':<16}: {'skipped':<18} (no data)")
        return

    metric_name = "Score"
    non_null = df["tstr_metric_name"].dropna()
    if not non_null.empty:
        metric_name = str(non_null.iloc[0])

    model_labels = ["Decision Tree", "Logistic / Ridge", "Random Forest", "MLP"]
    colors = [C_PRIMARY, C_SECONDARY, C_TERTIARY, C_QUATERNARY]
    mean_cols = ["tstr_tree_mean", "tstr_lr_mean", "tstr_rf_mean", "tstr_mlp_mean"]
    std_cols = ["tstr_tree_std", "tstr_lr_std", "tstr_rf_std", "tstr_mlp_std"]

    hlines = []
    if ctx.trtr_row is not None:
        for label, color, col in zip(model_labels, colors, mean_cols):
            val = pd.to_numeric(ctx.trtr_row.get(col), errors="coerce")
            if pd.notna(val):
                hlines.append((val, f"{label} (train)", color))

    _, ax = make_figure()
    line_plot_with_errorbands(
        ax,
        df,
        mean_cols=mean_cols,
        std_cols=std_cols,
        labels=[f"{l} (TSTR)" for l in model_labels],
        colors=colors,
        title=f"Utility across runs  ({metric_name}, mean ± 1 std, 10 seeds)",
        ylabel=metric_name,
        linestyle="-",
        hlines=hlines,
    )
    save_plot(ctx, "utility")
