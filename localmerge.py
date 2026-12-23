# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0
"""
Entry point of `sage.sh <config>`.

training.fl = null : generation.py + validation.py, unchanged.
training.fl = K    : Local+Merge instead of FedAvg, repeated for seeds 0, 1, 2:
    split the training set into K shards (same split as FedAvg), train one model per
    shard on its own, let each model generate its share, merge and shuffle, validate
    against the pooled train/test splits. Results go to localmerge_results.txt.
"""

import copy
import fcntl
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "data" / "localmerge"
DATA = ROOT / "data"
REPORT = ROOT / "localmerge_results.txt"
SEEDS = (0, 1, 2)
UTILITY_MODELS = ("tree", "lr", "rf", "mlp")
METRICS = (
    "accept_pct",
    "tvd",
    "corr",
    "dcr",
    "auc",
    "tpr_at_fpr_1",
    "util_pct",
    "tstr",
    "trtr",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(value, indent=2, ensure_ascii=False))


def write_atomic(path, text):
    """Never leave a half-written file that a parallel job could read."""
    temporary = path.with_name(f"{path.name}.tmp{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def python(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def run_client(config_file, previous_file):
    """One client: the normal generation pipeline on its own shard (own process)."""
    from generation import Generation

    ctx = Generation(config_file)
    ctx.setup()
    ctx.load_model()
    ctx.load_data()
    ctx.build_prompt()
    ctx.setup_finetuning()
    ctx.train()
    # Records of the previous clients: the merged table must not contain duplicates.
    ctx.previous_records = read_json(previous_file)
    ctx.generate()


def client_config(seed_config, shard_csv, n_pooled, n_shard, target, seed, client):
    config = copy.deepcopy(seed_config)
    config["dataset"].update(
        name=str(shard_csv),
        source="local",
        train_fraction=1,
        test_split=None,
        test_fraction=0,
    )
    config["training"]["fl"] = None
    # Same delta as centralized and FedAvg: 1 / (factor * pooled records).
    config["dp"]["delta_denominator_factor"] *= n_pooled / n_shard
    # Different seed per client: independent DP noise, shuffling and sampling.
    config["generation"].update(seed=1000 * seed + client, num_samples=target)
    return config


def train_client(config, run, previous, force):
    """Train and generate one client, or reuse it if it is complete and unchanged."""
    target = config["generation"]["num_samples"]
    done = WORK / "clients" / f"{run}_synthetic.json"
    if not force and done.exists():
        result = read_json(done)
        if result["config"] == config and len(result["records"]) == target:
            print(f"  {run}: already complete, reused")
            return result, False

    # Remove anything left by an interrupted or older run with the same name.
    synthetic = DATA / "synthetics" / f"{run}_synthetic.json"
    shard_name = Path(config["dataset"]["name"]).name
    shutil.rmtree(DATA / "adapters" / f"{run}_adapter", ignore_errors=True)
    for path in (
        done,
        synthetic,
        synthetic.with_suffix(".csv"),
        DATA / "datasets" / run / f"{shard_name}_train.csv",
        DATA / "datasets" / run / f"{shard_name}.json",
    ):
        path.unlink(missing_ok=True)

    config_file = WORK / "configs" / f"{run}.json"
    previous_file = WORK / "previous" / f"{run}.json"
    write_json(config_file, config)
    write_json(previous_file, previous)
    python(ROOT / "localmerge.py", "--client", config_file, previous_file)

    # Keep client files out of data/synthetics, which holds only merged tables.
    done.parent.mkdir(parents=True, exist_ok=True)
    synthetic.replace(done)
    synthetic.with_suffix(".csv").replace(done.with_suffix(".csv"))
    previous_file.unlink()
    return read_json(done), True


def run_seed(config, stem, seed):
    """Split, train K local models, merge their tables and validate. Returns metrics."""
    import pandas as pd

    from generation import Generation

    run_name = f"{stem}_localmerge_s{seed}"
    seed_config = copy.deepcopy(config)
    seed_config["generation"]["seed"] = seed
    seed_config_file = WORK / "configs" / f"{run_name}.json"
    write_json(seed_config_file, seed_config)

    # Pooled train/test splits, built by the pipeline itself.
    ctx = Generation(str(seed_config_file))
    ctx.setup()
    ctx.load_data()
    records = ctx.train_records
    clients = config["training"]["fl"]

    # Same split as _init_federated in generation/setup_finetuning.py
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    shards = [[records[i] for i in order[c::clients]] for c in range(clients)]

    total = ctx.num_samples
    if config["generation"]["num_samples"] == "train":
        targets = [len(shard) for shard in shards]
    else:
        targets = [total // clients + (c < total % clients) for c in range(clients)]

    merged, discarded, results, force = [], [], [], False
    for c, (shard, target) in enumerate(zip(shards, targets)):
        run = f"{run_name}_K{clients}_c{c + 1}"
        shard_csv = WORK / "shards" / f"{run}.csv"
        shard_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(shard, columns=list(shard[0]), dtype=object).to_csv(
            shard_csv, index=False
        )
        print(f"\n===========================| {run}: {len(shard)} records\n")
        cfg = client_config(
            seed_config, shard_csv, len(records), len(shard), target, seed, c
        )
        result, ran = train_client(cfg, run, merged, force)
        force = force or ran
        results.append(result)
        merged = merged + result["records"]
        discarded = discarded + result["discarded"]

    random.Random(seed).shuffle(merged)

    derived = [r["derived"] for r in results]
    summary = dict(derived[0])
    for key in ("batch_size", "sigma", "epsilon_achieved"):
        values = [d[key] for d in derived if d[key] is not None]
        summary[key] = max(values) if values else None
    synthetic = DATA / "synthetics" / f"{run_name}_synthetic.json"
    write_json(
        synthetic,
        {
            "config": seed_config,
            "derived": summary,
            "records": merged,
            "discarded": discarded,
            "timing": {"seconds": sum(r["timing"]["seconds"] for r in results)},
            "local_merge": {
                "shard_sizes": [len(s) for s in shards],
                "clients": derived,
            },
        },
    )
    frame = pd.DataFrame(merged, columns=list(ctx.required_fields), dtype=object)
    for field, ftype in ctx.required_fields.items():
        if ftype is float:
            frame[field] = frame[field].map(lambda v: None if v is None else float(v))
    frame.to_csv(synthetic.with_suffix(".csv"), index=False)

    python(ROOT / "validation.py", seed_config_file)
    values = metrics(read_json(synthetic))
    values.update(
        n_k=max(len(s) for s in shards),
        b_k=summary["batch_size"],
        sigma=summary["sigma"],
        eps_achieved=summary["epsilon_achieved"],
        records=len(merged),
    )
    return values


def metrics(result):
    m = result["metrics"]

    def mean_score(prefix):
        scores = [m["utility"][f"{prefix}_{k}"]["mean"] for k in UTILITY_MODELS]
        scores = [s for s in scores if s is not None]
        return sum(scores) / len(scores) if scores else None

    tstr, trtr = mean_score("tstr"), mean_score("trtr")
    valid, rejected = len(result["records"]), len(result["discarded"])
    mia = m["privacy"]["dcr_mia"]
    return {
        "accept_pct": 100 * valid / (valid + rejected),
        "tvd": m["fidelity"]["tvd"]["total"],
        "corr": m["fidelity"]["correlation"]["max_error"],
        "dcr": m["privacy"]["dcr_ratio"],
        "auc": mia["auc"],
        "tpr_at_fpr_1": mia["tpr_at_fpr_1"],
        "util_pct": 100 * tstr / trtr if tstr is not None and trtr else None,
        "tstr": tstr,
        "trtr": trtr,
    }


def fmt(value):
    return "n/a" if value is None else f"{value:.6g}"


def write_report():
    """Rebuild the text report from every finished configuration."""
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / "report.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _write_report()


def _write_report():
    lines = [
        "# Local+Merge results. std = sample standard deviation over the seeds (n-1).",
        "# util_pct = 100 * mean(TSTR) / mean(TRTR), NOT capped at 100.",
    ]
    for path in sorted((WORK / "results").glob("*.json")):
        r = read_json(path)
        lines += [
            "",
            (
                f"config={r['name']} model={r['model']} dataset={r['dataset']} "
                f"epsilon={r['epsilon']} K={r['K']}"
            ),
        ]
        first = r["seeds"]["0"]
        lines.append(
            f"n_k={first['n_k']} b_k={first['b_k']} sigma={fmt(first['sigma'])}"
        )
        lines.append("\t".join(["run", "records", "eps_achieved", *METRICS]))
        for seed, values in r["seeds"].items():
            lines.append(
                "\t".join(
                    [f"seed{seed}", str(values["records"]), fmt(values["eps_achieved"])]
                    + [fmt(values[k]) for k in METRICS]
                )
            )
        for label, function in (("mean", statistics.mean), ("std", statistics.stdev)):
            row = [label, "-", "-"]
            for key in METRICS:
                values = [v[key] for v in r["seeds"].values()]
                row.append(fmt(None if None in values else function(values)))
            lines.append("\t".join(row))
    write_atomic(REPORT, "\n".join(lines) + "\n")


def main(config_name):
    config_path = Path(config_name)
    if not config_path.is_absolute():
        config_path = ROOT / "configs" / config_name
    config = read_json(config_path)

    if not config["training"]["fl"]:
        python(ROOT / "generation.py", config_name)
        python(ROOT / "validation.py", config_name)
        return

    if config["generation"]["autocompletion"] is not None:
        raise ValueError("Local+Merge does not support generation.autocompletion")
    if config["training"]["epochs"] == 0:
        raise ValueError("Local+Merge requires training.epochs >= 1")

    stem = config_path.stem
    seeds = {str(seed): run_seed(config, stem, seed) for seed in SEEDS}
    write_json(
        WORK / "results" / f"{stem}.json",
        {
            "name": stem,
            "model": config["model"]["name"],
            "dataset": config["dataset"]["name"],
            "epsilon": config["dp"]["epsilon"],
            "K": config["training"]["fl"],
            "seeds": seeds,
        },
    )
    write_report()
    print(f"\nLocal+Merge completed: {REPORT}")


if __name__ == "__main__":
    if sys.argv[1] == "--client":
        run_client(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "--report":
        write_report()
    else:
        main(sys.argv[1])
