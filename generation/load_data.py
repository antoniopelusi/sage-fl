# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json
import math

import pandas as pd
from datasets import enable_progress_bars, load_dataset
from huggingface_hub.utils import enable_progress_bars as enable_hub_progress_bars
from tqdm.auto import tqdm

_NULL_STRINGS = {"nan", "none", "null", "na", "n/a", ""}


def run(ctx):
    """
    Run the LoadData stage, loading splits and derived values into the context.

    Sets `ctx.train_records` from the splits, `ctx.test_records` when `num_samples` is "test",
    then computes the training-derived values with `_set_training_derived_values`.
    """
    print("===========================| LoadData started...\n")

    ctx.train_records = _load_or_build_splits(ctx)
    if ctx.config["generation"]["num_samples"] == "test":
        ctx.test_records = _read_records(ctx, ctx.test_file)
    n_rows = len(ctx.train_records)
    _set_training_derived_values(ctx, n_rows)

    print("\n===========================| LoadData completed.")


def _set_training_derived_values(ctx, n_rows):
    """
    Compute `ctx.num_samples` and the batch, sampling, learning-rate and delta values.

    Resolves `num_samples` ("train", "test" or a number), then derives batch size and sample
    rate from the target rate and per-client rows (split by `fl`), the learning rate from a
    log-scaled batch size, and delta when epsilon is set; stores them in `ctx.derived`.
    """
    if ctx.config["generation"]["num_samples"] == "train":
        ctx.num_samples = n_rows
    elif ctx.config["generation"]["num_samples"] == "test":
        ctx.num_samples = len(ctx.test_records)
        if ctx.num_samples < 1:
            raise ValueError(
                "config.generation.num_samples is 'test' but the test set is empty"
            )
    else:
        ctx.num_samples = ctx.config["generation"]["num_samples"]
    fl = ctx.config["training"]["fl"]
    n_local = math.ceil(n_rows / fl) if fl else n_rows
    batch_size = round(ctx.config["training"]["sample_rate_target"] * n_local)
    if ctx.config["training"]["epochs"] > 0 and batch_size < 1:
        raise ValueError(
            f"Batch size rounds to 0 ({n_local} training records per training run): "
            "increase the training set, training.sample_rate_target or lower training.fl."
        )
    learning_rate = round(
        ctx.config["training"]["lr_base"]
        * math.log1p(batch_size / ctx.config["training"]["lr_ref_batch_size"])
        / math.log(2),
        7,
    )
    delta = (
        1.0 / (ctx.config["dp"]["delta_denominator_factor"] * n_rows)
        if ctx.config["dp"]["epsilon"] is not None
        else None
    )
    ctx.derived["batch_size"] = batch_size
    ctx.derived["sample_rate"] = round(batch_size / n_local, 7)
    ctx.derived["learning_rate"] = learning_rate
    ctx.derived["delta"] = delta


def _read_records(ctx, path):
    """
    Read a CSV split file into a list of record dicts.

    Loads all columns as objects, applies the configured column transforms and converts
    missing values to None.
    """
    df = pd.read_csv(path, dtype=object, keep_default_na=False, na_values=[""])
    df = _apply_column_transforms(ctx, df)
    return df.astype(object).where(df.notna(), None).to_dict("records")


def _load_dataset_frame(ctx, ds_name, split=None):
    """
    Load the raw dataset as a DataFrame from a local file or the Hugging Face hub.

    Local sources are read as JSON or CSV; otherwise the given split is loaded with
    `load_dataset` and a completed download progress bar is shown.
    """
    if ctx.config["dataset"]["source"] == "local":
        if ds_name.endswith(".json"):
            with open(ds_name, encoding="utf-8") as f:
                return pd.DataFrame(json.load(f), dtype=object)
        return pd.read_csv(ds_name, dtype=object, keep_default_na=False, na_values=[""])
    enable_progress_bars()
    enable_hub_progress_bars()
    df = load_dataset(ds_name, split=split).to_pandas()
    with tqdm(
        total=len(df),
        desc=f"  {'downloading':<16}",
        unit="rec",
        bar_format="{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
        ncols=1000,
    ) as bar:
        bar.update(len(df))
    return df


def _apply_column_transforms(ctx, df):
    """
    Restrict a DataFrame to the configured fields and cast them to their types.

    Drops unknown columns, adds missing ones, normalizes null values and converts each column
    to str, int or float as configured. Raises if a non-nullable field contains nulls.
    """
    dataset_cfg = ctx.config["dataset"]
    keep = set(dataset_cfg["fields"].keys())
    df.drop(columns=[c for c in df.columns if c not in keep], inplace=True)
    for col in keep:
        if col not in df.columns:
            df[col] = None
    for col, fcfg in dataset_cfg["fields"].items():
        type_str = fcfg["type"]
        null_mask = df[col].isna()
        if type_str == "str":
            null_mask = null_mask | df[col].astype(str).str.strip().str.lower().isin(
                _NULL_STRINGS
            )
            df[col] = df[col].where(~null_mask, other=None)
            df[col] = df[col].apply(lambda x: None if pd.isna(x) else str(x))
        elif type_str == "int":
            df[col] = pd.Series(
                [None if m else _to_int(x) for x, m in zip(df[col], null_mask)],
                index=df.index,
                dtype=object,
            )
        elif type_str == "float":
            df[col] = df[col].where(~null_mask, other=None)
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].where(df[col].notna(), other=None)
            df[col] = df[col].apply(lambda x: float(x) if x is not None else None)
        null_count = df[col].isna().sum()
        if null_count > 0 and col not in ctx.nullable_fields:
            raise ValueError(
                f"Non-nullable field '{col}' has {null_count} null value(s) after loading."
            )
    return df


def _to_int(value):
    """
    Convert a value to int, or return None if it is not numeric.

    Tries `int` directly, then falls back to `pandas.to_numeric` to handle values like float
    strings.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        number = pd.to_numeric(value, errors="coerce")
        return None if pd.isna(number) else int(number)


def _discard_stale_splits(ctx):
    """
    Delete the saved splits when the dataset config or seed has changed.

    Compares the stored fingerprint in `ctx.split_file` with the current dataset config and
    seed, removes the train and test files on mismatch, then rewrites the fingerprint.
    """
    fingerprint = {
        "dataset": ctx.config["dataset"],
        "seed": ctx.config["generation"]["seed"],
    }
    if ctx.split_file.exists() and (
        json.loads(ctx.split_file.read_text(encoding="utf-8")) != fingerprint
    ):
        print(f"  {'splits':<16}: {'config changed':<18} (rebuilding)")
        ctx.train_file.unlink(missing_ok=True)
        if ctx.test_file:
            ctx.test_file.unlink(missing_ok=True)
    ctx.split_file.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")


def _load_or_build_splits(ctx):
    """
    Return the train records, creating missing train and test split files first.

    After discarding stale splits, builds the missing CSV files from the dataset: separate
    train/test splits when a test split is configured, otherwise a train sample and a test
    sample drawn from the remaining rows. Subsampling uses the fractions and seed.
    """
    _discard_stale_splits(ctx)
    dataset_cfg = ctx.config["dataset"]
    ds_name = dataset_cfg["name"]
    train_frac = float(dataset_cfg["train_fraction"])
    test_frac = float(dataset_cfg["test_fraction"])
    seed = ctx.config["generation"]["seed"]

    if dataset_cfg["test_split"] is not None:
        if not ctx.train_file.exists():
            print(f"  {'train':<16}: {'not found'}")
            df = _load_dataset_frame(ctx, ds_name, dataset_cfg["train_split"])
            df = _apply_column_transforms(ctx, df)
            subset = (
                df
                if train_frac >= 1.0
                else df.sample(frac=train_frac, random_state=seed)
            )
            subset.to_csv(ctx.train_file, index=False)
        else:
            print(f"  {'train':<16}: {'found'}")
        if ctx.test_file and not ctx.test_file.exists():
            print(f"  {'test':<16}: {'not found'}")
            df = _load_dataset_frame(ctx, ds_name, dataset_cfg["test_split"])
            df = _apply_column_transforms(ctx, df)
            subset = (
                df if test_frac >= 1.0 else df.sample(frac=test_frac, random_state=seed)
            )
            subset.to_csv(ctx.test_file, index=False)
        elif ctx.test_file:
            print(f"  {'test':<16}: {'found'}")
        else:
            print(f"  {'test':<16}: {'disabled':<18} (test_fraction=0)")
    else:
        if not ctx.train_file.exists() or (
            ctx.test_file and not ctx.test_file.exists()
        ):
            df = _load_dataset_frame(ctx, ds_name, dataset_cfg["train_split"])
            df = _apply_column_transforms(ctx, df)
            train_subset = (
                df
                if train_frac >= 1.0
                else df.sample(frac=train_frac, random_state=seed)
            )
            if not ctx.train_file.exists():
                print(f"  {'train':<16}: {'not found'}")
                train_subset.to_csv(ctx.train_file, index=False)
            else:
                print(f"  {'train':<16}: {'found'}")
            if ctx.test_file and not ctx.test_file.exists():
                print(f"  {'test':<16}: {'not found'}")
                remaining = df.loc[df.index.difference(train_subset.index)]
                frac_remaining = test_frac / (1.0 - train_frac)
                test_subset = (
                    remaining
                    if frac_remaining >= 1.0
                    else remaining.sample(frac=frac_remaining, random_state=seed)
                )
                test_subset.to_csv(ctx.test_file, index=False)
            elif ctx.test_file:
                print(f"  {'test':<16}: {'found'}")
        else:
            print(f"  {'train':<16}: {'found'}")
            if ctx.test_file:
                print(f"  {'test':<16}: {'found'}")
            else:
                print(f"  {'test':<16}: {'disabled':<18} (test_fraction=0)")

    return _read_records(ctx, ctx.train_file)
