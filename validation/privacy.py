# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from typing import cast

import numpy as np
from risk_assessment.classification import (
    DatasetClassification,
    DatasetClassificationConfiguration,
)
from risk_assessment.classification.identifiers import (
    Age,
    GenderLong,
    Job,
    NationalIdentity,
)
from risk_assessment.classification.identifiers.recommended_list import HIPAA
from risk_assessment.vulnerability.brute.brute import brute_algorithm
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_DIRECT_IDENTIFIER_TYPES: frozenset[str] = frozenset(
    {
        "SSN",
        "Email",
        "Person",
        "URI",
        "IP",
        "IBAN",
        "CreditCard",
        "Phone",
        "USPhone",
        "SWIFT",
        "NationalIdentity",
        "USPostalAddress",
    }
)

_DIRECT_ID_MIN_FREQUENCY: float = 0.10

_QI_CLASSIFIER = DatasetClassification(
    DatasetClassificationConfiguration(
        identifiers=cast(list, HIPAA)
        + [
            Age(),
            GenderLong(),
            Job(),
            NationalIdentity(),
        ]
    )
)


def run(ctx):
    """
    Run the privacy stage on the validation context.

    Prints banners, then computes DCR, quasi-identifiers, DCR membership inference and
    duplicate counts, in that order.
    """
    print("===========================| Privacy started...\n")

    _compute_dcr(ctx)
    _compute_qi(ctx)
    _compute_dcr_mia(ctx)
    _compute_duplicates(ctx)

    print("\n===========================| Privacy completed.")


def _encode_and_scale(train_df, synt_df, num_cols, cat_cols, extra_dfs=None):
    """
    Return the train, synthetic and extra dataframes as scaled numeric arrays.

    Categorical columns are one-hot encoded and appended to the numeric ones, with the
    encoder fitted on train only. A StandardScaler fitted on train is applied to all.
    """
    all_dfs = [train_df, synt_df] + (extra_dfs or [])

    if cat_cols:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        enc.fit(train_df[cat_cols])
        arrays = []
        for df in all_dfs:
            num = df[num_cols].values if num_cols else np.empty((len(df), 0))
            cat = enc.transform(df[cat_cols])
            arrays.append(np.hstack([num, cat]))
    else:
        arrays = [df[num_cols].values for df in all_dfs]

    scaler = StandardScaler()
    scaler.fit(arrays[0])
    return tuple(scaler.transform(a) for a in arrays)


def _compute_dcr(ctx):
    """
    Compute the distance to closest record (DCR) between synthetic and train data.

    Skips if data is missing. On scaled rows without nulls, stores in ctx.metrics["privacy"]
    the mean synthetic-to-train nearest-neighbor distance, the mean train-to-train distance
    (excluding self) and their ratio.
    """
    if ctx.train_df is None or ctx.synt_df is None:
        print(f"  {'dcr':<16}: {'skipped':<18} (no data)")
        return

    all_cols = ctx.num_cols + ctx.cat_cols
    train_df = ctx.train_df[all_cols].dropna()
    synt_df = ctx.synt_df[all_cols].dropna()

    train_scaled, synt_scaled = _encode_and_scale(
        train_df, synt_df, ctx.num_cols, ctx.cat_cols
    )

    nn_st = NearestNeighbors(n_neighbors=1).fit(train_scaled)
    dist_st, _ = nn_st.kneighbors(synt_scaled)

    nn_tt = NearestNeighbors(n_neighbors=2).fit(train_scaled)
    dist_tt, _ = nn_tt.kneighbors(train_scaled)
    train_nn_dist = dist_tt[:, 1]

    ctx.metrics["privacy"]["dcr_mean_synt_to_train"] = round(float(dist_st.mean()), 4)
    ctx.metrics["privacy"]["dcr_train_mean"] = round(float(train_nn_dist.mean()), 4)
    ctx.metrics["privacy"]["dcr_ratio"] = round(
        ctx.metrics["privacy"]["dcr_mean_synt_to_train"]
        / ctx.metrics["privacy"]["dcr_train_mean"],
        4,
    )
    print(f"  {'dcr':<16}: done")


def _compute_qi(ctx):
    """
    Compute the quasi-identifier combinations in train and synthetic data.

    Skips if data is missing. Categorical columns whose best classified type is a direct
    identifier with frequency of at least 0.10 are excluded; the remaining ones are searched
    with brute_algorithm (k=5, prune=True) on each dataset, and the combinations, their counts
    and the excluded columns are stored in ctx.metrics["privacy"].
    """
    if ctx.train_df is None or ctx.synt_df is None:
        print(f"  {'qi':<16}: {'skipped':<18} (no data)")
        return

    all_cols = ctx.num_cols + ctx.cat_cols
    train_df = ctx.train_df[all_cols].dropna()
    synt_df = ctx.synt_df[all_cols].dropna()

    k = 5
    direct_cols = set()

    if ctx.cat_cols:
        report = _QI_CLASSIFIER.classify(train_df[ctx.cat_cols])
        direct_cols = {
            col
            for col, t in report.best_types.items()
            if t in _DIRECT_IDENTIFIER_TYPES
            and report.reports[col].get(t, 0.0) >= _DIRECT_ID_MIN_FREQUENCY
        }

    qi_cat_cols = [c for c in ctx.cat_cols if c not in direct_cols]

    qi_train = (
        brute_algorithm(train_df[qi_cat_cols], k, prune=True) if qi_cat_cols else []
    )
    qi_synt = (
        brute_algorithm(synt_df[qi_cat_cols], k, prune=True) if qi_cat_cols else []
    )

    ctx.metrics["privacy"]["qi_count_train"] = len(qi_train)
    ctx.metrics["privacy"]["qi_count_synt"] = len(qi_synt)
    ctx.metrics["privacy"]["qi_train"] = [list(qi) for qi in qi_train]
    ctx.metrics["privacy"]["qi_synt"] = [list(qi) for qi in qi_synt]
    ctx.metrics["privacy"]["direct_excluded"] = (
        sorted(direct_cols) if ctx.cat_cols else []
    )
    print(f"  {'qi':<16}: done")


def _compute_duplicates(ctx):
    """
    Count synthetic records duplicating the original data and each other.

    Counts the discarded records with the matching reason when the generation config in
    ctx.raw filtered that kind of duplicate (original: default off, synthetic: default on);
    otherwise counts them directly from the records. Stores both in ctx.metrics["privacy"].
    """
    raw = getattr(ctx, "raw", None) or {}
    config = raw.get("config") or {}
    gen_cfg = config.get("generation") or {}
    filter_orig = gen_cfg.get("filter_original_duplicates", False)
    filter_synt = gen_cfg.get("filter_synthetic_duplicates", True)
    discarded = raw.get("discarded") or []
    synt_records = raw.get("records") or []

    if filter_orig:
        dup_orig = sum(1 for d in discarded if d.get("reason") == "duplicate_original")
    elif ctx.train_df is not None and not ctx.train_df.empty and synt_records:
        cols = [
            c
            for c in (ctx.synt_df.columns if ctx.synt_df is not None else [])
            if c in ctx.train_df.columns
        ]
        train_sigs = {
            tuple(str(r.get(c)) for c in cols)
            for r in ctx.train_df[cols].to_dict(orient="records")
        }
        dup_orig = sum(
            1 for r in synt_records if tuple(str(r.get(c)) for c in cols) in train_sigs
        )
    else:
        dup_orig = 0

    if filter_synt:
        dup_synt = sum(1 for d in discarded if d.get("reason") == "duplicate_synthetic")
    elif synt_records:
        cols = (
            list(ctx.synt_df.columns)
            if ctx.synt_df is not None
            else list(synt_records[0].keys())
        )
        sigs = [tuple(str(r.get(c)) for c in cols) for r in synt_records]
        dup_synt = len(sigs) - len(set(sigs))
    else:
        dup_synt = 0

    ctx.metrics["privacy"]["dup_orig_count"] = dup_orig
    ctx.metrics["privacy"]["dup_synt_count"] = dup_synt
    print(f"  {'duplicates':<16}: done")


def _compute_dcr_mia(ctx):
    """
    Run the DCR-based membership inference attack on train versus test records.

    Skips if train, test or synthetic data is missing. Scales rows without nulls, balances
    members and non-members (seed 42), then runs the attack on all features and, when
    present, on numeric-only and categorical-only ones.
    """
    if ctx.train_df is None or ctx.test_df is None or ctx.synt_df is None:
        print(f"  {'dcr_mia':<16}: {'skipped':<18} (no data)")
        return

    all_cols = ctx.num_cols + ctx.cat_cols
    train_df = ctx.train_df[all_cols].dropna()
    synt_df = ctx.synt_df[all_cols].dropna()
    test_df = ctx.test_df[all_cols].dropna()

    train_scaled, synt_scaled, test_scaled = _encode_and_scale(
        train_df, synt_df, ctx.num_cols, ctx.cat_cols, extra_dfs=[test_df]
    )

    n_num = len(ctx.num_cols)
    n_cat = train_scaled.shape[1] - n_num

    rng = np.random.default_rng(42)
    members_bal, nonmembers_bal, _ = _balance(train_scaled, test_scaled, rng)

    _run_dcr_mia_variant(ctx, "dcr_mia", members_bal, nonmembers_bal, synt_scaled)

    if n_num > 0:
        _run_dcr_mia_variant(
            ctx,
            "dcr_mia_num",
            members_bal[:, :n_num],
            nonmembers_bal[:, :n_num],
            synt_scaled[:, :n_num],
        )

    if n_cat > 0:
        _run_dcr_mia_variant(
            ctx,
            "dcr_mia_cat",
            members_bal[:, n_num:],
            nonmembers_bal[:, n_num:],
            synt_scaled[:, n_num:],
        )


def _run_dcr_mia_variant(ctx, key, members, nonmembers, synt_scaled):
    """
    Run one membership inference variant and store its metrics under a key.

    Scores members and non-members by DCR, computes the ROC metrics and writes AUC, accuracy
    and TPR at 0.1% and 1% FPR into ctx.metrics["privacy"][key].
    """
    scores, labels = _dcr_mia_scores(members, nonmembers, synt_scaled)
    auc, acc, tpr_01, tpr_1 = _roc_metrics(scores, labels)
    ctx.metrics["privacy"][key]["auc"] = auc
    ctx.metrics["privacy"][key]["accuracy"] = acc
    ctx.metrics["privacy"][key]["tpr_at_fpr_01"] = tpr_01
    ctx.metrics["privacy"][key]["tpr_at_fpr_1"] = tpr_1
    print(f"  {key:<16}: done")


def _balance(members, non_members, rng):
    """
    Return equal-sized random subsets of members and non-members and their size.

    Samples without replacement as many rows as the smaller set from each using the given rng.
    """
    n = min(len(members), len(non_members))
    idx_m = rng.choice(len(members), n, replace=False)
    idx_nm = rng.choice(len(non_members), n, replace=False)
    return members[idx_m], non_members[idx_nm], n


def _dcr_mia_scores(members_scaled, nonmembers_scaled, synt_scaled):
    """
    Return attack scores and membership labels from distances to synthetic data.

    The score is the negated nearest synthetic-record distance; members are labeled 1 and
    non-members 0, concatenated in that order.
    """
    nn = NearestNeighbors(n_neighbors=1).fit(synt_scaled)
    dist_m, _ = nn.kneighbors(members_scaled)
    dist_nm, _ = nn.kneighbors(nonmembers_scaled)

    n = len(members_scaled)
    scores = np.concatenate([-dist_m.flatten(), -dist_nm.flatten()])
    labels = np.concatenate([np.ones(n), np.zeros(n)])
    return scores, labels


def _roc_metrics(scores, labels):
    """
    Return AUC, accuracy and TPR at 0.1% and 1% FPR for the given scores.

    Accuracy uses the threshold maximizing TPR minus FPR; TPR values are given in percent.
    """
    fpr, tpr, thresholds = roc_curve(labels, scores)
    auc = round(float(roc_auc_score(labels, scores)), 4)
    best_idx = np.argmax(tpr - fpr)
    threshold = thresholds[best_idx]
    preds = (scores >= threshold).astype(int)
    acc = round(float(np.mean(preds == labels)), 4)

    def tpr_at(target_fpr):
        """
        Return the TPR in percent at the largest ROC point not above a target FPR.

        Finds that point with searchsorted on the FPR array, clamps the index to a valid
        range and rounds the result to 4 decimals.
        """
        idx = max(0, int(np.searchsorted(fpr, target_fpr, side="right")) - 1)
        idx = min(idx, len(tpr) - 1)
        return round(float(tpr[idx]) * 100, 4)

    return auc, acc, tpr_at(0.001), tpr_at(0.01)
