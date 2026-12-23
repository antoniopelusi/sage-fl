# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from ._plot import (
    C_PRIMARY,
    C_SECONDARY,
    C_TERTIARY,
    apply_style,
    line_plot,
    make_figure,
    save_plot,
)


def run(ctx):
    """
    Run the fidelity plotting step for the current pair.

    Applies the plot style, then saves the TVD plot and the correlation error plot from
    ctx.metrics_df.
    """
    print("===========================| Fidelity started...\n")

    apply_style()
    _plot_tvd(ctx)
    _plot_correlation(ctx)

    print("\n===========================| Fidelity completed.")


def _plot_tvd(ctx):
    """
    Plot and save the Total Variation Distance (TVD) across runs.

    Skips the plot if ctx.metrics_df is missing, empty, or has no tvd_total values. Otherwise
    plots the numerical, categorical, and total TVD lines and saves fidelity_tvd.svg.
    """
    df = ctx.metrics_df
    if df is None or df.empty or df["tvd_total"].isna().all():
        print(f"  {'tvd':<16}: {'skipped':<18} (no data)")
        return

    _, ax = make_figure()
    line_plot(
        ax,
        df,
        y_cols=["tvd_numerical", "tvd_categorical", "tvd_total"],
        labels=["Numerical", "Categorical", "Total"],
        colors=[C_SECONDARY, C_TERTIARY, C_PRIMARY],
        title="TVD — marginal distribution distance across runs",
        ylabel="TVD  [0 = perfect, 1 = worst]",
        ylim=(0.0, 1.05),
    )
    save_plot(ctx, "fidelity_tvd")


def _plot_correlation(ctx):
    """
    Plot and save the Pearson correlation preservation error across runs.

    Skips the plot if ctx.metrics_df is missing, empty, or has no corr_max_error values.
    Otherwise plots the max and total correlation error lines and saves fidelity_correlation.svg.
    """
    df = ctx.metrics_df
    if df is None or df.empty or df["corr_max_error"].isna().all():
        print(f"  {'correlation':<16}: {'skipped':<18} (no data)")
        return

    _, ax = make_figure()
    line_plot(
        ax,
        df,
        y_cols=["corr_max_error", "corr_total_error"],
        labels=["Max error", "Total error"],
        colors=[C_PRIMARY, C_SECONDARY],
        title="Correlation — Pearson matrix preservation error across runs",
        ylabel="Absolute error",
    )
    save_plot(ctx, "fidelity_correlation")
