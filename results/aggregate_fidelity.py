# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from ._plot import (
    apply_style,
    common_ylim,
    grouped_line,
    make_figure,
    no_icl,
    save_plot,
)


def run(ctx):
    """
    Run the fidelity stage of the results aggregation.

    Applies the plot style, then draws the TVD and correlation-error plots from `ctx`,
    printing start and completion banners.
    """
    print("===========================| Fidelity started...\n")

    apply_style()
    _plot_tvd(ctx)
    _plot_correlation(ctx)

    print("\n===========================| Fidelity completed.")


def _plot_tvd(ctx):
    """
    Plot the total TVD of synthetic data for each dataset.

    Skips with a message when `ctx.metrics_df` is empty or has no `tvd_total` data. Otherwise,
    for each dataset with values, it draws a grouped line plot (y in [0, 1.05]) and a dynamic
    one (no ICL rows, shared y-limits), saved as `fidelity_tvd_<dataset>[_dynamic]`.
    """
    df = ctx.metrics_df
    if df is None or df.empty or df["tvd_total"].isna().all():
        print(f"  {'tvd':<16}: {'skipped':<18} (no data)")
        return

    datasets = sorted(df["dataset"].unique())
    for dataset in datasets:
        sub = df[df["dataset"] == dataset]
        if sub["tvd_total"].isna().all():
            continue
        for dynamic in (False, True):
            _, ax = make_figure()
            grouped_line(
                ax,
                no_icl(sub) if dynamic else sub,
                y_col="tvd_total",
                title=f"TVD total — {dataset} (across models and privacy levels)",
                ylabel="TVD  [0 = perfect, 1 = worst]",
                ylim=common_ylim(df, "tvd_total") if dynamic else (0.0, 1.05),
            )
            save_plot(ctx, f"fidelity_tvd_{dataset}" + ("_dynamic" if dynamic else ""))


def _plot_correlation(ctx):
    """
    Plot the maximum correlation error of synthetic data for each dataset.

    Skips with a message when `ctx.metrics_df` is empty or has no `corr_max_error` data.
    Otherwise, for each dataset with values, it draws a grouped line plot and a dynamic one
    (no ICL rows, shared y-limits), saved as `fidelity_correlation_<dataset>[_dynamic]`.
    """
    df = ctx.metrics_df
    if df is None or df.empty or df["corr_max_error"].isna().all():
        print(f"  {'correlation':<16}: {'skipped':<18} (no data)")
        return

    datasets = sorted(df["dataset"].unique())
    for dataset in datasets:
        sub = df[df["dataset"] == dataset]
        if sub["corr_max_error"].isna().all():
            continue
        for dynamic in (False, True):
            _, ax = make_figure()
            grouped_line(
                ax,
                no_icl(sub) if dynamic else sub,
                y_col="corr_max_error",
                title=f"Correlation max error — {dataset} (across models and privacy levels)",
                ylabel="Absolute error",
                ylim=common_ylim(df, "corr_max_error") if dynamic else None,
            )
            save_plot(
                ctx, f"fidelity_correlation_{dataset}" + ("_dynamic" if dynamic else "")
            )
