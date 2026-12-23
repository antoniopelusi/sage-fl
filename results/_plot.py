# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ._common import eps_sort_key

matplotlib.use("Agg")

_PALETTE = sns.color_palette("colorblind")
C_PRIMARY = _PALETTE[0]
C_SECONDARY = _PALETTE[1]
C_TERTIARY = _PALETTE[2]
C_QUATERNARY = _PALETTE[3]
C_NEUTRAL = "#888888"

_FIGSIZE = (10, 4)
_FIGSIZE_WIDE = (14, 4)


def apply_style():
    """
    Configure global Seaborn and Matplotlib plot styling.

    Sets a whitegrid theme with scaled fonts and updates the rcParams for figure DPI, save DPI,
    and default figure size.
    """
    sns.set_theme(style="whitegrid", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "figure.figsize": _FIGSIZE,
        }
    )


def dynamic_ylim(values, pad=0.08):
    """
    Calculate padded y-axis limits based on the min and max of numeric values.

    Drops non-numeric and null entries, then pads the min and max by pad times their span. Uses
    10% of the absolute max (at least 1e-6) as span when the span is not positive.
    """
    vals = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    lo, hi = float(vals.min()), float(vals.max())
    span = hi - lo
    if span <= 0:
        span = max(abs(hi), 1e-6) * 0.1
    return (lo - pad * span, hi + pad * span)


def no_icl(df):
    """
    Filter out in-context learning runs from a metrics DataFrame.

    Keeps the rows whose epsilon column, as a string, does not start with 'icl'.
    """
    return df[~df["epsilon"].astype(str).str.startswith("icl")]


def common_ylim(df, col, pad=0.08):
    """
    Compute padded y-axis limits for a column across non-ICL runs.

    Filters the DataFrame to exclude ICL runs and calculates dynamic limits with the given padding.
    """
    return dynamic_ylim(no_icl(df)[col], pad=pad)


def make_figure(wide=False):
    """
    Create and return a new Matplotlib figure with its axes.

    Returns a 1x2 subplot grid with the wide figure size when wide is true, otherwise a single
    subplot with the default figure size.
    """
    if wide:
        return plt.subplots(1, 2, figsize=_FIGSIZE_WIDE)
    return plt.subplots()


def save_plot(ctx, name):
    """
    Save the active figure as an SVG file in the context plots directory.

    Applies a tight layout, writes <name>.svg with a tight bounding box, and closes the figure.
    """
    plt.tight_layout()
    plt.savefig(ctx.plots_dir / f"{name}.svg", format="svg", bbox_inches="tight")
    plt.close()


def _setup_ax(ax, df, title, ylabel, ylim, legend=True):
    """
    Configure axis titles, labels, tick marks, legend, and limits.

    Uses the run column as 45-degree x-axis tick labels, sets the title and y-axis label, and
    optionally enables the legend and the y-limits.
    """
    xlabels = df["run"].astype(str).tolist()
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(xlabels, rotation=45, ha="right")
    if legend:
        ax.legend(frameon=True)
    if ylim is not None:
        ax.set_ylim(ylim)


def line_plot(
    ax,
    df,
    y_cols,
    labels,
    colors,
    title,
    ylabel,
    baseline=None,
    ylim=None,
    reference_cols=None,
    reference_labels=None,
):
    """
    Plot metric lines across runs with optional reference lines and horizontal baseline.

    Plots each y column as a marked line, then the dashed reference columns and the optional
    baseline (value, label) as a horizontal line, and applies the common axis styling.
    """
    x = range(len(df))
    for y_col, label, color in zip(y_cols, labels, colors):
        ax.plot(
            x,
            pd.to_numeric(df[y_col], errors="coerce"),
            marker="o",
            linewidth=2,
            color=color,
            label=label,
        )
    for ref_col, ref_label in zip(reference_cols or [], reference_labels or []):
        ax.plot(
            x,
            pd.to_numeric(df[ref_col], errors="coerce"),
            marker=None,
            linewidth=1.5,
            linestyle="--",
            color=C_NEUTRAL,
            alpha=0.7,
            label=ref_label,
        )
    if baseline is not None:
        value, blabel = baseline
        ax.axhline(
            value, color=C_NEUTRAL, linestyle="--", linewidth=1, alpha=0.7, label=blabel
        )
    _setup_ax(ax, df, title, ylabel, ylim)


def line_plot_with_errorbands(
    ax,
    df,
    mean_cols,
    std_cols,
    labels,
    colors,
    title,
    ylabel,
    ylim=None,
    linestyle="-",
    legend=True,
    hlines=None,
):
    """
    Plot metric mean lines with standard deviation bands and optional horizontal lines.

    Plots each mean column with a shaded band of one standard deviation, then adds the dashed
    horizontal lines from hlines (value, label, color) and applies the common axis styling.
    """
    x = list(range(len(df)))
    for mean_col, std_col, label, color in zip(mean_cols, std_cols, labels, colors):
        mean = pd.to_numeric(df[mean_col], errors="coerce")
        std = pd.to_numeric(df[std_col], errors="coerce")
        ax.plot(
            x,
            mean,
            marker="o",
            linewidth=2,
            color=color,
            label=label,
            linestyle=linestyle,
        )
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15)
    for value, label, color in hlines or []:
        ax.axhline(
            value,
            color=color,
            linestyle="--",
            linewidth=1.5,
            alpha=0.7,
            label=label,
        )
    _setup_ax(ax, df, title, ylabel, ylim, legend=legend)


def grouped_line(ax, df, y_col, title, ylabel, ylim=None, baseline=None):
    """
    Plot one metric line per model over the sorted epsilon values.

    Sorts the unique epsilons with eps_sort_key and the models by name, reindexes each model's
    rows on the epsilons, and plots one colored line per model. Adds the optional baseline,
    prefixes numeric epsilon tick labels with "dp_", and places the legend outside the axes.
    """
    epsilons = sorted(df["epsilon"].unique(), key=eps_sort_key)
    models = sorted(df["model"].unique())
    x = range(len(epsilons))
    colors = (
        sns.color_palette("tab10", len(models))
        if len(models) <= 10
        else sns.color_palette("tab20", len(models))
    )

    for i, model in enumerate(models):
        sub = df[df["model"] == model].copy()
        sub = sub.set_index("epsilon").reindex(epsilons)
        ax.plot(
            x,
            pd.to_numeric(sub[y_col], errors="coerce"),
            marker="o",
            linewidth=2,
            color=colors[i % len(colors)],
            label=model,
        )

    if baseline is not None:
        value, blabel = baseline
        ax.axhline(
            value, color=C_NEUTRAL, linestyle="--", linewidth=1, alpha=0.7, label=blabel
        )

    xlabels = [
        f"dp_{e}" if e != "no_dp" and not str(e).startswith(("icl", "dp_")) else str(e)
        for e in epsilons
    ]
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=45, ha="right")
    ax.legend(frameon=True, bbox_to_anchor=(1.02, 1), loc="upper left")
    if ylim is not None:
        ax.set_ylim(ylim)
