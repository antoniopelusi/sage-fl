import argparse
import faulthandler
import json
import os

faulthandler.enable()

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import transformers
from be_great import GReaT
from transformers import AutoTokenizer

import baseline_common as bc

NAME = "GReaT"
LLM = "tabularisai/Qwen3-0.3B-distil"
EPOCHS = 2
BATCH_SIZE = 128
MICRO_BATCH = 32
MARGIN = 16


def _max_length(train, tokenizer):
    sample = train.sample(min(len(train), 5000), random_state=0)
    texts = [", ".join(f"{c} is {v}" for c, v in row.items()) for row in sample.to_dict("records")]
    longest = max(len(ids) for ids in tokenizer(texts)["input_ids"])
    return max(100, longest + MARGIN)


def main(force=False):
    tokenizer = AutoTokenizer.from_pretrained(LLM)
    rows = []
    for ds in bc.DATASETS:
        t = bc.load_task(ds)
        train = bc.prepare_train(t)
        max_length = _max_length(train, tokenizer)
        for seed in bc.SEEDS:
            path = bc.SYN_DIR / f"{NAME}_{ds}_s{seed}_synthetic.json"
            if path.exists() and not force:
                print(f"\n=== {NAME} | {ds} | seed {seed} | skip (exists: {path.name})", flush=True)
                prev = json.loads(path.read_text(encoding="utf-8"))
                rows.append((ds, seed, len(prev["records"]), prev["discarded"]))
                bc.write_summary(NAME, rows)
                continue
            print(f"\n=== {NAME} | {ds} | seed {seed}", flush=True)
            transformers.set_seed(seed)
            model = GReaT(
                llm=LLM,
                epochs=EPOCHS,
                batch_size=MICRO_BATCH,
                gradient_accumulation_steps=BATCH_SIZE // MICRO_BATCH,
                experiment_dir=str(bc.OUT_DIR / "great_tmp"),
                save_strategy="no",
                seed=seed,
            )
            model.model = model.model.float()
            model.fit(train)
            records, discarded = bc.collect(
                t, lambda m: model.sample(n_samples=m, max_length=max_length)
            )
            bc.save_synthetic(
                t, NAME, seed, records, discarded,
                {"library": "be_great", "llm": LLM, "epochs": EPOCHS,
                 "batch_size": BATCH_SIZE, "max_length": max_length},
            )
            rows.append((ds, seed, len(records), discarded))
            bc.write_summary(NAME, rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="regenerate and overwrite existing synthetics")
    main(force=ap.parse_args().force)
