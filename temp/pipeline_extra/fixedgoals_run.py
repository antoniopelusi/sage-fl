# TEMPORARY patch: 10 records for every unique goal found in train.
# Usage (from repo root), same as generation.py / sage.sh:
#   .venv/bin/python fixedgoals_run.py <CONFIG_FILE>
import importlib
import json
import random
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PER_GOAL = 10

if len(sys.argv) != 2:
    sys.exit(f"Usage: {sys.argv[0]} <CONFIG_FILE>")

sys.path.insert(0, str(ROOT))
from generation import Generation

# NB: `generation.generate` as attribute is the run() function, so go through importlib
gen_mod = importlib.import_module("generation.generate")


def fixed_goal_queue(ctx):
    goals = sorted({r["goal"] for r in ctx.train_records})
    prefills = [
        json.dumps({"goal": g}, ensure_ascii=False)[:-1] + ","
        for g in goals
        for _ in range(PER_GOAL)
    ]
    random.shuffle(prefills)
    return deque(prefills)


# generate.py already re-queues the prefill of every rejected record,
# so each goal ends up with exactly PER_GOAL accepted records.
gen_mod._build_prefill_queue = fixed_goal_queue

ctx = Generation(sys.argv[1])
ctx.setup()
ctx.load_model()
ctx.load_data()
n_goals = len({r["goal"] for r in ctx.train_records})
ctx.num_samples = n_goals * PER_GOAL  # overrides config num_samples
print(f"  {'unique goals':<16}: {n_goals} x {PER_GOAL} = {ctx.num_samples}")
ctx.build_prompt()
ctx.setup_finetuning()
ctx.train()
ctx.generate()
