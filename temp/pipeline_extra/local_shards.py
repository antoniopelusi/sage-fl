# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0
"""Split a training table into the FedAvg client shards, for the local-only baseline.

Writes one CSV per shard in data/shards/ and one config per shard in configs/local/.
Run from the repository root:

    .venv/bin/python temp/pipeline_extra/local_shards.py --seeds 0 1 2
"""

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from generation import Generation  # noqa: E402

MODELS = ["Qwen3.5-2B", "granite-3.3-2b-instruct"]
SUFFIXES = ["", "_dp_1"]  # no DP, epsilon = 1
CLIENTS = [2, 3]


def base_config(model, dataset, suffix):
    return ROOT / "supplementary" / "configs" / f"{model}_{dataset}{suffix}.json"


def train_records(dataset):
    """Load the training records through sage itself, in the order used by FedAvg."""
    ctx = Generation(str(base_config(MODELS[0], dataset, "")))
    ctx.setup()
    ctx.load_data()
    return ctx.train_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="adult")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    records = train_records(args.dataset)
    shards_dir = ROOT / "data" / "shards"
    configs_dir = ROOT / "configs" / "local"
    shards_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for seed in args.seeds:
        for k in CLIENTS:
            # Same split as _init_federated in generation/setup_finetuning.py
            order = list(range(len(records)))
            random.Random(seed).shuffle(order)
            for c in range(k):
                shard = [records[i] for i in order[c::k]]
                name = f"{args.dataset}_local_K{k}_c{c + 1}_s{seed}"
                csv_path = shards_dir / f"{name}.csv"
                columns = list(shard[0])
                pd.DataFrame(shard, columns=columns, dtype=object).to_csv(
                    csv_path, index=False
                )
                print(f"{csv_path.name}: {len(shard)} records")

                for model in MODELS:
                    for suffix in SUFFIXES:
                        base = base_config(model, args.dataset, suffix)
                        config = copy.deepcopy(json.loads(base.read_text("utf-8")))
                        config["dataset"].update(
                            name=str(csv_path),
                            source="local",
                            train_fraction=1,
                            test_split=None,
                            test_fraction=0,
                        )
                        config["training"]["fl"] = None
                        # delta = 1 / (10 n), with n the size of the pooled table
                        config["dp"]["delta_denominator_factor"] = (
                            10 * len(records) / len(shard)
                        )
                        config["generation"].update(seed=seed, num_samples="train")
                        out = configs_dir / f"{model}_{name}{suffix}.json"
                        out.write_text(json.dumps(config, indent=2), "utf-8")
                        count += 1

    print(f"\n{count} configs written to {configs_dir}")


if __name__ == "__main__":
    main()
