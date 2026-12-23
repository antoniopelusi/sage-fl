# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(ctx):
    """
    Run the setup stage on the validation context.

    Prints banners, initializes paths and metadata via _init_paths_and_meta and prints the
    synthetic file name.
    """
    print("===========================| Setup started...\n")

    _init_paths_and_meta(ctx)

    print(f"  {'synthetic':<16}: {ctx.synthetic_file.name}")

    print("\n===========================| Setup completed.")


def _init_paths_and_meta(ctx):
    """
    Initialize file paths, target and column groups on the context from the config.

    Locates data/synthetics/<config stem>_synthetic.json (raises FileNotFoundError if absent)
    and reads its embedded config. Sets the target, num/cat/str columns (free-text strings,
    i.e. str fields without a range, are excluded from cat_cols and printed) and the
    data/datasets train/test CSV paths (test only if test_fraction > 0, else None).
    """
    stem = Path(ctx.config_file).stem
    ctx.synthetic_file = (
        _PROJECT_ROOT / "data" / "synthetics" / f"{stem}_synthetic.json"
    )
    if not ctx.synthetic_file.exists():
        raise FileNotFoundError(f"Synthetic file not found: {ctx.synthetic_file}")

    raw = json.loads(ctx.synthetic_file.read_text(encoding="utf-8"))
    config = raw.get("config") or {}

    ds_base = config["dataset"]["name"].split("/")[-1]
    dataset_dir = _PROJECT_ROOT / "data" / "datasets" / stem

    type_map = {"int": int, "str": str, "float": float}
    required_fields = {
        k: type_map[v["type"]] for k, v in config["dataset"]["fields"].items()
    }

    target_entry = next(
        ((k, v) for k, v in config["dataset"]["fields"].items() if v["is_target"]),
        None,
    )
    ctx.target_field = target_entry[0] if target_entry else None
    ctx.target_type = type_map[target_entry[1]["type"]] if target_entry else None

    ctx.num_cols = [k for k, v in required_fields.items() if v in (int, float)]
    free_text = [
        k
        for k, v in config["dataset"]["fields"].items()
        if v["type"] == "str" and v["range"] is None
    ]
    ctx.cat_cols = [
        k for k, v in required_fields.items() if v is str and k not in free_text
    ]
    if free_text:
        print(f"  {'free text':<16}: {', '.join(free_text)} (excluded)")

    ctx.str_cols = [k for k, v in required_fields.items() if v is str]
    ctx.train_file = dataset_dir / f"{ds_base}_train.csv"
    ctx.test_file = (
        (dataset_dir / f"{ds_base}_test.csv")
        if config["dataset"]["test_fraction"] > 0
        else None
    )
