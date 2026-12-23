# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json

import pandas as pd


def run(ctx):
    """
    Run the load-data stage on the validation context.

    Prints banners, loads the datasets via _load_datasets and prints the synthetic record count.
    """
    print("===========================| LoadData started...\n")

    _load_datasets(ctx)

    print(f"  {'synthetic':<16}: {len(ctx.synt_df)} records")

    print("\n===========================| LoadData completed.")


def _load_datasets(ctx):
    """
    Load the synthetic JSON and the train and test CSV files into the context.

    Sets ctx.raw to the parsed JSON and ctx.synt_df to its "records". Reads train and test
    CSVs with ctx.str_cols kept as str and only empty cells as NA, setting None if the file
    is not set or does not exist.
    """
    raw = json.loads(ctx.synthetic_file.read_text(encoding="utf-8"))

    ctx.raw = raw
    ctx.synt_df = pd.DataFrame(raw.get("records", []))

    train_file = ctx.train_file
    test_file = ctx.test_file

    read = {
        "dtype": {c: str for c in ctx.str_cols},
        "keep_default_na": False,
        "na_values": [""],
    }

    if train_file and train_file.exists():
        ctx.train_df = pd.read_csv(train_file, **read)
    else:
        ctx.train_df = None

    if test_file and test_file.exists():
        ctx.test_df = pd.read_csv(test_file, **read)
    else:
        ctx.test_df = None
