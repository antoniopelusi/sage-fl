# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import classification_report, r2_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

_N_SEEDS = 10
_LR_MAX_ITER = 1000
_MLP_MAX_ITER = 500
_ONE_HOT_MODELS = ("lr", "mlp")


def run(ctx):
    """
    Run the utility stage on the validation context.

    Prints banners and computes the TSTR and TRTR model scores via _compute_utility.
    """
    print("===========================| Utility started...\n")

    _compute_utility(ctx)

    print("\n===========================| Utility completed.")


def _compute_utility(ctx):
    """
    Compute TSTR and TRTR scores of tree, lr, rf and mlp models on the test set.

    Skips if the target or any dataset is missing. Picks R2 for numeric targets (standardized
    with train stats) or macro F1 for classification (test and synthetic rows with unseen
    labels are dropped), builds features, runs the models trained on synthetic (TSTR) and on
    train (TRTR) data, and stores mean and std over seeds in ctx.metrics["utility"].
    """
    if (
        ctx.target_field is None
        or ctx.train_df is None
        or ctx.test_df is None
        or ctx.synt_df is None
    ):
        print(f"  {'utility':<16}: {'skipped':<18} (no data)")
        return

    is_regression = ctx.target_type in (float, int)
    target_col = ctx.target_field

    num_cols = [c for c in ctx.num_cols if c != target_col]
    cat_cols = [c for c in ctx.cat_cols if c != target_col]

    drop_cols = [target_col] + num_cols
    train_df, test_df, synt_df = (
        df.fillna({c: "NULL" for c in cat_cols}).dropna(subset=drop_cols)
        for df in (ctx.train_df, ctx.test_df, ctx.synt_df)
    )

    if is_regression:
        metric_name = "R2"
        label_map = None
        is_multiclass = False
    else:
        unique_labels = sorted(set(train_df[target_col].dropna().astype(str).unique()))
        label_map = {v: i for i, v in enumerate(unique_labels)}
        metric_name = "F1"
        is_multiclass = len(unique_labels) > 2

    if not is_regression:
        test_df = test_df[test_df[target_col].astype(str).isin(label_map)]
        synt_df = synt_df[synt_df[target_col].astype(str).isin(label_map)]

    x_num_train_real, x_cat_train_real, y_train_real = _prepare_arrays(
        train_df, num_cols, cat_cols, target_col, is_regression, label_map=label_map
    )
    x_num_test, x_cat_test, y_test = _prepare_arrays(
        test_df, num_cols, cat_cols, target_col, is_regression, label_map=label_map
    )
    x_num_train_synt, x_cat_train_synt, y_train_synt = _prepare_arrays(
        synt_df, num_cols, cat_cols, target_col, is_regression, label_map=label_map
    )

    if is_regression:
        mean, std = float(y_train_real.mean()), float(y_train_real.std())
        norm = std if std != 0 else 1.0
        y_train_real = (y_train_real - mean) / norm
        y_train_synt = (y_train_synt - mean) / norm
        y_test = (y_test - mean) / norm

    tstr_features = {
        one_hot: _transform_features(
            x_num_train_synt,
            x_cat_train_synt,
            x_num_test,
            x_cat_test,
            x_num_ref=x_num_train_real,
            x_cat_ref=x_cat_train_real,
            one_hot=one_hot,
        )
        for one_hot in (False, True)
    }
    trtr_features = {
        one_hot: _transform_features(
            x_num_train_real,
            x_cat_train_real,
            x_num_test,
            x_cat_test,
            one_hot=one_hot,
        )
        for one_hot in (False, True)
    }

    tstr_scores = _run_models(
        tstr_features, y_train_synt, y_test, is_regression, is_multiclass
    )
    for m in tstr_scores:
        print(f"  {'tstr_' + m:<16}: done")
    trtr_scores = _run_models(
        trtr_features, y_train_real, y_test, is_regression, is_multiclass
    )
    for m in trtr_scores:
        print(f"  {'trtr_' + m:<16}: done")

    ctx.metrics["utility"]["metric_name"] = metric_name
    for m in ["tree", "lr", "rf", "mlp"]:
        ctx.metrics["utility"][f"tstr_{m}"]["mean"] = round(
            float(np.mean(tstr_scores[m])), 4
        )
        ctx.metrics["utility"][f"tstr_{m}"]["std"] = round(
            float(np.std(tstr_scores[m])), 4
        )
        ctx.metrics["utility"][f"trtr_{m}"]["mean"] = round(
            float(np.mean(trtr_scores[m])), 4
        )
        ctx.metrics["utility"][f"trtr_{m}"]["std"] = round(
            float(np.std(trtr_scores[m])), 4
        )


def _can_early_stop(y_train, is_regression):
    """
    Return whether MLP early stopping can use a valid 10% validation split.

    For regression the split and the remainder need at least 2 samples; for classification
    every class needs at least 2 samples and both parts need at least as many samples as classes.
    """
    n = len(y_train)
    val_size = math.ceil(0.1 * n)
    if is_regression:
        return val_size >= 2 and n - val_size >= 2
    _, counts = np.unique(y_train, return_counts=True)
    n_classes = len(counts)
    return bool(
        counts.min() >= 2 and val_size >= n_classes and n - val_size >= n_classes
    )


def _run_models(features, y_train, y_test, is_regression, is_multiclass):
    """
    Return per-seed test scores for the tree, lr, rf and mlp models.

    For each seed, fits the regressors or classifiers on the matching one-hot or ordinal
    features and scores R2 on regression or macro F1 on classification.
    """
    model_names = ["tree", "lr", "rf", "mlp"]
    scores = {m: [] for m in model_names}
    early_stopping = _can_early_stop(y_train, is_regression)

    for seed in range(_N_SEEDS):
        if is_regression:
            models = {
                "tree": DecisionTreeRegressor(max_depth=28, random_state=seed),
                "rf": RandomForestRegressor(max_depth=28, random_state=seed),
                "lr": Ridge(max_iter=500, random_state=seed),
                "mlp": MLPRegressor(
                    max_iter=_MLP_MAX_ITER,
                    early_stopping=early_stopping,
                    random_state=seed,
                ),
            }
        else:
            models = {
                "tree": DecisionTreeClassifier(max_depth=28, random_state=seed),
                "rf": RandomForestClassifier(max_depth=28, random_state=seed),
                "lr": LogisticRegression(max_iter=_LR_MAX_ITER, random_state=seed),
                "mlp": MLPClassifier(
                    max_iter=_MLP_MAX_ITER,
                    early_stopping=early_stopping,
                    random_state=seed,
                ),
            }

        for m_name in model_names:
            model = models[m_name]
            x_train_df, x_test_df = features[m_name in _ONE_HOT_MODELS]
            model.fit(x_train_df, y_train)

            if is_regression:
                preds = model.predict(x_test_df)
                score = float(r2_score(y_test, preds))
            else:
                probs = model.predict_proba(x_test_df)
                labels = (
                    probs.argmax(axis=1)
                    if is_multiclass
                    else np.round(probs[:, 1]).astype(int)
                )
                report = classification_report(
                    y_test, labels, output_dict=True, zero_division=0
                )
                score = float(report["macro avg"]["f1-score"])

            scores[m_name].append(score)

    return scores


def _prepare_arrays(df, num_cols, cat_cols, target_col, is_regression, label_map=None):
    """
    Return numeric features, categorical features and target arrays from a dataframe.

    Features are None when their column list is empty. The target is float32 for
    regression, otherwise mapped to integer ids through label_map.
    """
    x_num = df[num_cols].values.astype(np.float32) if num_cols else None
    x_cat = df[cat_cols].values.astype(object) if cat_cols else None
    raw_y = df[target_col].values
    if is_regression:
        y = raw_y.astype(np.float32)
    else:
        y = np.array([label_map[v] for v in raw_y], dtype=int)
    return x_num, x_cat, y


def _transform_features(
    x_num_train,
    x_cat_train,
    x_num_test,
    x_cat_test,
    x_num_ref=None,
    x_cat_ref=None,
    one_hot=False,
):
    """
    Return train and test feature dataframes from numeric and categorical arrays.

    Numeric columns are min-max scaled and categorical ones one-hot or ordinal encoded, with
    scaler and encoders fitted on the reference arrays if given (else train). Unseen test
    categories get a new code (ordinal) or zeros (one-hot); parts are concatenated into
    DataFrames with integer column names.
    """
    parts_train, parts_test = [], []

    if x_num_train is not None:
        normalizer = MinMaxScaler(clip=one_hot)
        normalizer.fit(x_num_ref if x_num_ref is not None else x_num_train)
        parts_train.append(normalizer.transform(x_num_train))
        parts_test.append(normalizer.transform(x_num_test))

    if x_cat_train is not None and one_hot:
        ohe = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        )
        ohe.fit(x_cat_ref if x_cat_ref is not None else x_cat_train)
        parts_train.append(ohe.transform(x_cat_train))
        parts_test.append(ohe.transform(x_cat_test))
    elif x_cat_train is not None:
        unknown_value = np.iinfo(np.int64).max - 3
        oe = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=unknown_value,
            dtype=np.int64,
        )
        oe.fit(x_cat_ref if x_cat_ref is not None else x_cat_train)
        cat_train = oe.transform(x_cat_train)
        cat_test = oe.transform(x_cat_test)

        enc_max = np.array([len(cats) - 1 for cats in oe.categories_])
        for col_idx in range(cat_test.shape[1]):
            cat_test[cat_test[:, col_idx] == unknown_value, col_idx] = (
                enc_max[col_idx] + 1
            )

        parts_train.append(cat_train)
        parts_test.append(cat_test)

    x_train_arr = np.concatenate(parts_train, axis=1)
    x_test_arr = np.concatenate(parts_test, axis=1)

    x_train_df = pd.DataFrame(x_train_arr, columns=range(x_train_arr.shape[1]))
    x_test_df = pd.DataFrame(x_test_arr, columns=range(x_test_arr.shape[1]))

    return x_train_df, x_test_df
