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
    Run the utility stage of the results aggregation.

    Applies the plot style, then draws the TSTR utility plots from `ctx`, printing start
    and completion banners.
    """
    print("===========================| Utility started...\n")

    apply_style()
    _plot_utility(ctx)

    print("\n===========================| Utility completed.")


def _plot_utility(ctx):
    """
    Plot the average TSTR utility of synthetic data for each dataset.

    Skips with a message when `ctx.metrics_df` is empty or has no `tstr_avg_mean` data.
    Otherwise, for each dataset with values, it takes the metric name from `tstr_metric_name`
    (default "Score") and draws a grouped line plot and a dynamic one (no ICL rows, shared
    y-limits), saved as `utility_<dataset>[_dynamic]`.
    """
    df = ctx.metrics_df
    if df is None or df.empty or df["tstr_avg_mean"].isna().all():
        print(f"  {'utility':<16}: {'skipped':<18} (no data)")
        return

    datasets = sorted(df["dataset"].unique())
    for dataset in datasets:
        sub = df[df["dataset"] == dataset]
        if sub["tstr_avg_mean"].isna().all():
            continue
        metric_name = "Score"
        non_null = sub["tstr_metric_name"].dropna()
        if not non_null.empty:
            metric_name = str(non_null.iloc[0])

        for dynamic in (False, True):
            _, ax = make_figure()
            grouped_line(
                ax,
                no_icl(sub) if dynamic else sub,
                y_col="tstr_avg_mean",
                title=f"Utility (TSTR avg) — {dataset}  ({metric_name})",
                ylabel=metric_name,
                ylim=common_ylim(df, "tstr_avg_mean") if dynamic else None,
            )
            save_plot(ctx, f"utility_{dataset}" + ("_dynamic" if dynamic else ""))
