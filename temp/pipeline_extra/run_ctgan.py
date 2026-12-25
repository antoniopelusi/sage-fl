import argparse
import faulthandler
import json
import os

faulthandler.enable()

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

from ctgan import CTGAN

import baseline_common as bc

NAME = "CTGAN"
EPOCHS = 100


def main(force=False):
    rows = []
    for ds in bc.DATASETS:
        t = bc.load_task(ds)
        discrete = [c for c, ty in t.types.items() if ty is str]
        for seed in bc.SEEDS:
            path = bc.SYN_DIR / f"{NAME}_{ds}_s{seed}_synthetic.json"
            if path.exists() and not force:
                print(f"\n=== {NAME} | {ds} | seed {seed} | skip (exists: {path.name})", flush=True)
                prev = json.loads(path.read_text(encoding="utf-8"))
                rows.append((ds, seed, len(prev["records"]), prev["discarded"]))
                bc.write_summary(NAME, rows)
                continue
            print(f"\n=== {NAME} | {ds} | seed {seed}", flush=True)
            train = bc.prepare_train(t)
            model = CTGAN(epochs=EPOCHS)
            model.set_random_state(seed)
            model.fit(train, discrete)
            records, discarded = bc.collect(t, model.sample)
            bc.save_synthetic(
                t, NAME, seed, records, discarded,
                {"library": "ctgan", "epochs": model._epochs, "batch_size": model._batch_size},
            )
            rows.append((ds, seed, len(records), discarded))
            bc.write_summary(NAME, rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="regenerate and overwrite existing synthetics")
    main(force=ap.parse_args().force)
