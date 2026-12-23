# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run(ctx):
    """
    Run the setup stage of the results aggregation.

    Initializes the paths on `ctx` via `_init_paths`, printing start and completion banners.
    """
    print("===========================| Setup started...\n")

    _init_paths(ctx)

    print("\n===========================| Setup completed.")


def _init_paths(ctx):
    """
    Set the input and output paths on the context.

    Sets `ctx.synthetics_dir`, `ctx.plots_dir` and `ctx.output_file` under `data/` in the
    project root, raises FileNotFoundError if the synthetics directory is missing, and
    creates the plots directory.
    """
    ctx.synthetics_dir = _PROJECT_ROOT / "data" / "synthetics"
    ctx.plots_dir = _PROJECT_ROOT / "data" / "results"
    ctx.output_file = _PROJECT_ROOT / "data" / "results" / "results.csv"

    if not ctx.synthetics_dir.exists():
        raise FileNotFoundError(f"Synthetics directory not found: {ctx.synthetics_dir}")

    ctx.plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"  {'plots_dir':<16}: {ctx.plots_dir}")
    print(f"  {'output_file':<16}: {ctx.output_file}")
