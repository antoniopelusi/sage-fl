# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import numpy as np


def run(ctx):
    """
    Run the fidelity stage on the validation context.

    Prints start and end banners and computes TVD metrics, then correlation metrics, in order.
    """
    print("===========================| Fidelity started...\n")

    _compute_tvd_metrics(ctx)
    _compute_correlation_metrics(ctx)

    print("\n===========================| Fidelity completed.")


def _compute_tvd_metrics(ctx):
    """
    Compute mean TVD over numerical, categorical and all columns.

    Skips if train or synthetic data is missing. Per-column TVDs between train and synthetic
    data are averaged over each group and over all columns, and stored in
    ctx.metrics["fidelity"]["tvd"] (None for a group with no columns).
    """
    if ctx.train_df is None or ctx.synt_df is None:
        print(f"  {'tvd':<16}: {'skipped':<18} (no data)")
        return

    num_tvds = {
        col: _tvd_numerical(ctx.train_df[col], ctx.synt_df[col]) for col in ctx.num_cols
    }
    cat_tvds = {
        col: _tvd_categorical(ctx.train_df[col], ctx.synt_df[col])
        for col in ctx.cat_cols
    }

    mean_num = round(float(np.mean(list(num_tvds.values()))), 4) if num_tvds else None
    mean_cat = round(float(np.mean(list(cat_tvds.values()))), 4) if cat_tvds else None
    all_tvds = list(num_tvds.values()) + list(cat_tvds.values())
    mean_tot = round(float(np.mean(all_tvds)), 4) if all_tvds else None

    ctx.metrics["fidelity"]["tvd"]["numerical"] = mean_num
    ctx.metrics["fidelity"]["tvd"]["categorical"] = mean_cat
    ctx.metrics["fidelity"]["tvd"]["total"] = mean_tot
    print(f"  {'tvd':<16}: done")


def _tvd_numerical(s1, s2, bins=50):
    """
    Return the TVD between two numeric series, ignoring nulls.

    Both are histogrammed on shared equal-width bins and the half L1 distance of the
    normalized counts is taken. Returns 0.0 if either series is empty after dropping nulls.
    """
    s1_clean = s1.dropna()
    s2_clean = s2.dropna()
    if s1_clean.empty or s2_clean.empty:
        return 0.0
    edges = np.linspace(
        min(s1_clean.min(), s2_clean.min()),
        max(s1_clean.max(), s2_clean.max()),
        bins + 1,
    )
    p, _ = np.histogram(s1_clean, bins=edges)
    q, _ = np.histogram(s2_clean, bins=edges)
    p = p / p.sum() if p.sum() > 0 else p
    q = q / q.sum() if q.sum() > 0 else q
    return round(0.5 * float(np.abs(p - q).sum()), 4)


def _tvd_categorical(s1, s2):
    """
    Return the TVD between two categorical series, treating nulls as "NULL".

    Relative frequencies are computed over the union of categories (missing ones count as 0)
    and the half L1 distance between them is taken.
    """
    s1_filled = s1.fillna("NULL")
    s2_filled = s2.fillna("NULL")
    cats = set(s1_filled.unique()) | set(s2_filled.unique())
    p = s1_filled.value_counts(normalize=True).reindex(cats, fill_value=0)
    q = s2_filled.value_counts(normalize=True).reindex(cats, fill_value=0)
    return round(0.5 * float(np.abs(p - q).sum()), 4)


def _compute_correlation_metrics(ctx):
    """
    Compute the correlation differences between train and synthetic numeric columns.

    Skips if there are fewer than two numeric columns or data is missing. The absolute
    difference of the correlation matrices is taken over the upper triangle, and the max,
    sum and worst pair are stored in ctx.metrics["fidelity"]["correlation"].
    """
    if len(ctx.num_cols) < 2 or ctx.train_df is None or ctx.synt_df is None:
        print(f"  {'correlation':<16}: {'disabled':<18} (num_cols < 2)")
        return

    corr_orig = ctx.train_df[ctx.num_cols].corr()
    corr_synt = ctx.synt_df[ctx.num_cols].corr()

    corr_diff = (corr_orig - corr_synt).abs()
    upper_tri_mask = np.triu(np.ones(corr_diff.shape), k=1).astype(bool)
    diff_elements = corr_diff.where(upper_tri_mask).stack()

    if diff_elements.empty:
        return

    max_error = float(diff_elements.max())
    total_error = float(diff_elements.sum())
    worst_pair = diff_elements.idxmax()

    ctx.metrics["fidelity"]["correlation"]["max_error"] = round(max_error, 4)
    ctx.metrics["fidelity"]["correlation"]["total_error"] = round(total_error, 4)
    ctx.metrics["fidelity"]["correlation"]["worst_pair"] = list(worst_pair)
    print(f"  {'correlation':<16}: done")
