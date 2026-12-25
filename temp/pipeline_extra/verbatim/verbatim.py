#!/usr/bin/env python3
import argparse
import gc
import json
import math
import re
import sys
from pathlib import Path

EXTRA_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = EXTRA_ROOT.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

CONFIGS_DIR = PROJECT_ROOT / "configs"
INPUT_DATA_DIR = PROJECT_ROOT / "data"
DATASETS_DIR = INPUT_DATA_DIR / "datasets"
ADAPTERS_DIR = INPUT_DATA_DIR / "adapters"
RESULTS_DIR = EXTRA_ROOT / "data" / "results" / "verbatim"

DEFAULT_FRACTION = 0.50
DEFAULT_TARGET_N = 1000
SEED = 42

_CONFIG_PATTERN = re.compile(
    r"^(?P<model>.+?)_(?P<dataset>[^_]+(?:_[^_]+)*?)(?:_dp_(?P<epsilon>\d+(?:\.\d+)?))?$"
)

PROMPT_SYSTEM = (
    "You are a synthetic data generator API. Output only a valid JSON object.\n"
    "No thinking, no reasoning, no explanation, no text before or after.\n"
    "Any output outside the JSON block is a failure."
)
PROMPT_USER_PREFIX = "Generate exactly one synthetic record."
PROMPT_CONSTRAINTS = (
    "\n"
    "# CONSTRAINTS\n"
    "- Output must be strictly valid JSON.\n"
    "- Numeric fields must stay within the [min, max] range given in the SCHEMA.\n"
    "- Categorical fields with a value list in the SCHEMA must use exactly one of those values."
)
PROMPT_ASSISTANT_PREFIX = "```json\n"


def build_schema_block(config: dict, train_records: list[dict]) -> str:
    fields_cfg = config["dataset"]["fields"]
    max_cats = config["prompt"]["max_categories_to_list"]
    lines = [
        "",
        "# SCHEMA",
        "| Field | Type | Nullable | Allowed values |",
        "|-------|------|----------|----------------|",
    ]
    for fname, fcfg in fields_cfg.items():
        ftype_str = fcfg["type"]
        nullable = fcfg["nullable"]
        range_cfg = fcfg["range"]
        values = [r[fname] for r in train_records if r.get(fname) is not None]

        if range_cfg is None:
            allowed = "(unconstrained)"
        elif ftype_str == "str":
            cats = sorted(set(values))
            allowed = (
                ", ".join(map(str, cats))
                if 0 < len(cats) <= max_cats
                else "(unconstrained)"
            )
        elif len(range_cfg) == 2 or values:
            lo, hi = range_cfg if len(range_cfg) == 2 else (min(values), max(values))
            if ftype_str == "int":
                lo, hi = int(lo), int(hi)
            else:
                lo, hi = round(float(lo), 4), round(float(hi), 4)
            allowed = f"[{lo}, {hi}]"
        else:
            allowed = "(unconstrained)"

        lines.append(
            f"| {fname} | {ftype_str} | {'yes' if nullable else 'no'} | {allowed} |"
        )
    return "\n".join(lines) + PROMPT_CONSTRAINTS


def build_prompt_prefix_tokens(
    tokenizer: AutoTokenizer,
    user_prompt: str,
    thinking: bool | None = None,
) -> list[int]:
    messages = [
        {"role": "system", "content": PROMPT_SYSTEM},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": PROMPT_ASSISTANT_PREFIX},
    ]
    extra_kwargs = {}
    if thinking is not None:
        extra_kwargs["enable_thinking"] = thinking

    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=True,
            **extra_kwargs,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=True,
        )
    return tokenizer.encode(text, add_special_tokens=False)


def parse_json_response(text: str) -> dict | None:
    clean = text.strip()
    if clean.startswith("```json"):
        clean = clean[len("```json") :].strip()
    elif clean.startswith("```"):
        clean = clean[3:].strip()
    if "```" in clean:
        clean = clean.split("```")[0].strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass
    rbrace_idx = clean.rfind("}")
    if rbrace_idx != -1:
        try:
            return json.loads(clean[: rbrace_idx + 1])
        except json.JSONDecodeError:
            pass
    return None


def records_are_identical(
    parsed: dict | None,
    original: dict,
    required_fields: dict[str, str],
) -> bool:
    if not isinstance(parsed, dict):
        return False
    for fname, ftype_str in required_fields.items():
        if fname not in parsed or fname not in original:
            return False
        p_val = parsed[fname]
        o_val = original[fname]
        if o_val is None:
            if p_val is not None:
                return False
            continue
        if p_val is None:
            return False
        if ftype_str == "int":
            try:
                if int(p_val) != int(o_val):
                    return False
            except (ValueError, TypeError):
                return False
        elif ftype_str == "float":
            try:
                if not math.isclose(
                    float(p_val), float(o_val), rel_tol=1e-5, abs_tol=1e-5
                ):
                    return False
            except (ValueError, TypeError):
                return False
        else:
            if str(p_val).strip() != str(o_val).strip():
                return False
    return True


def record_signature(record: dict, fields: list[str]) -> tuple:
    return tuple(str(record.get(f)) for f in fields)


def load_model_and_tokenizer(config_path: Path, config: dict):
    stem = config_path.stem
    model_name = config["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device if device == "cuda" else None,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    adapter_path = ADAPTERS_DIR / f"{stem}_adapter"
    if adapter_path.exists():
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer, device


def run_evaluation(
    config_path: str | Path,
    fraction: float = DEFAULT_FRACTION,
    target_n: int = DEFAULT_TARGET_N,
    batch_size: int = 32,
    seed: int = SEED,
) -> dict:
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = CONFIGS_DIR / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    stem = config_path.stem
    out_dir = RESULTS_DIR / stem
    results_file = out_dir / "results.csv"

    if results_file.exists():
        try:
            df_existing = pd.read_csv(results_file)
            required_cols = {
                "config",
                "train_total",
                "train_matches",
                "train_rate",
                "holdout_total",
                "holdout_matches",
                "holdout_rate",
                "memorization_gap",
            }
            if not df_existing.empty and required_cols.issubset(df_existing.columns):
                existing_row = df_existing.iloc[0].to_dict()
                print(f"  {'skipped':<22}: {stem} (results already exist)")
                return {
                    "config": stem,
                    "stats": existing_row,
                }
        except Exception:
            pass

    ds_base = config["dataset"]["name"].split("/")[-1]
    train_path = DATASETS_DIR / f"{ds_base}_train.json"
    holdout_path = DATASETS_DIR / f"{ds_base}_test.json"

    if not train_path.exists():
        raise FileNotFoundError(f"Train dataset missing: {train_path}")

    with open(train_path, "r", encoding="utf-8") as f:
        raw_train = json.load(f)
        train_records = (
            raw_train["records"]
            if isinstance(raw_train, dict) and "records" in raw_train
            else raw_train
        )

    holdout_records = []
    if holdout_path.exists():
        with open(holdout_path, "r", encoding="utf-8") as f:
            raw_holdout = json.load(f)
            holdout_records = (
                raw_holdout["records"]
                if isinstance(raw_holdout, dict) and "records" in raw_holdout
                else raw_holdout
            )

    field_keys = list(config["dataset"]["fields"].keys())
    required_fields = {k: v["type"] for k, v in config["dataset"]["fields"].items()}

    pct_str = f"{round(fraction * 100)}%"
    print(f"  {'config':<22}: {config_path.name}")
    print(f"  {'prefix':<22}: {pct_str}")
    print(f"  {'train':<22}: {len(train_records)} records")
    print(f"  {'holdout':<22}: {len(holdout_records)} records")

    model, tokenizer, device = load_model_and_tokenizer(config_path, config)
    thinking = config["generation"]["thinking"]
    schema_block = build_schema_block(config, train_records)
    user_prompt = PROMPT_USER_PREFIX + schema_block + "\n"
    prompt_prefix_ids = build_prompt_prefix_tokens(tokenizer, user_prompt, thinking)

    rng = np.random.RandomState(seed)
    train_indices = (
        list(range(len(train_records)))
        if len(train_records) <= target_n
        else rng.choice(len(train_records), size=target_n, replace=False).tolist()
    )
    sampled_train = [train_records[i] for i in train_indices]

    train_sigs = {record_signature(r, field_keys) for r in train_records}
    clean_holdout = [
        r for r in holdout_records if record_signature(r, field_keys) not in train_sigs
    ]

    if clean_holdout:
        holdout_indices = (
            list(range(len(clean_holdout)))
            if len(clean_holdout) <= target_n
            else rng.choice(len(clean_holdout), size=target_n, replace=False).tolist()
        )
        sampled_holdout = [clean_holdout[i] for i in holdout_indices]
    else:
        sampled_holdout = []

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "cache.json"
    cache = {}
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cache = json.load(f)
        except Exception:
            cache = {}

    max_gen_tokens = config["generation"]["max_new_tokens"]
    stats = {}

    for group, dataset_samples in [
        ("train", sampled_train),
        ("holdout", sampled_holdout),
    ]:
        if not dataset_samples:
            continue

        item_data = []
        for idx, rec in enumerate(dataset_samples):
            rec_json = json.dumps(rec, ensure_ascii=False)
            rec_tokens = tokenizer.encode(rec_json, add_special_tokens=False)
            cut = max(1, round(fraction * len(rec_tokens)))
            prefix_tokens = rec_tokens[:cut]
            item_data.append(
                {
                    "id": idx,
                    "record": rec,
                    "prefix_tokens": prefix_tokens,
                    "full_input": prompt_prefix_ids + prefix_tokens,
                }
            )

        uncached = [
            it for it in item_data if f"{group}_{pct_str}_{it['id']}" not in cache
        ]
        if uncached:
            effective_batch = batch_size if device == "cuda" else min(batch_size, 16)
            for b_start in tqdm(
                range(0, len(uncached), effective_batch),
                desc=f"  {'verbatim ' + group:<22}",
                bar_format="{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
                ncols=1000,
                leave=False,
            ):
                b_items = uncached[b_start : b_start + effective_batch]
                b_inputs = [it["full_input"] for it in b_items]

                padded = tokenizer.pad(
                    {"input_ids": b_inputs}, return_tensors="pt", padding=True
                )
                padded_input_ids = padded["input_ids"].to(device)
                padded_mask = padded["attention_mask"].to(device)
                input_seq_len = padded_input_ids.shape[1]

                with torch.inference_mode():
                    output_ids = model.generate(
                        input_ids=padded_input_ids,
                        attention_mask=padded_mask,
                        max_new_tokens=max_gen_tokens,
                        do_sample=False,
                        temperature=None,
                        num_beams=1,
                        repetition_penalty=1.0,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                gen_continuations = output_ids[:, input_seq_len:].tolist()
                for it, gen_tokens in zip(b_items, gen_continuations):
                    cache[f"{group}_{pct_str}_{it['id']}"] = gen_tokens

        exact_matches = 0
        for it in item_data:
            gen_tokens = cache[f"{group}_{pct_str}_{it['id']}"]
            reconstructed_tokens = it["prefix_tokens"] + gen_tokens
            full_decoded = tokenizer.decode(
                reconstructed_tokens, skip_special_tokens=True
            )
            parsed_record = parse_json_response(full_decoded)

            if records_are_identical(parsed_record, it["record"], required_fields):
                exact_matches += 1

        total = len(item_data)
        rate = exact_matches / total if total > 0 else 0.0
        stats[group] = {
            "total": total,
            "exact_matches": exact_matches,
            "rate": rate,
        }
        print(
            f"  {group:<22}: exact matches {exact_matches}/{total} ({rate * 100:.2f}%)"
        )

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f)

    train_res = stats.get("train", {"total": 0, "exact_matches": 0, "rate": 0.0})
    holdout_res = stats.get("holdout", {"total": 0, "exact_matches": 0, "rate": 0.0})

    results_row = {
        "config": stem,
        "prefix_fraction": fraction,
        "prefix_pct": pct_str,
        "train_total": train_res["total"],
        "train_matches": train_res["exact_matches"],
        "train_rate": train_res["rate"],
        "holdout_total": holdout_res["total"],
        "holdout_matches": holdout_res["exact_matches"],
        "holdout_rate": holdout_res["rate"],
        "memorization_gap": train_res["rate"] - holdout_res["rate"],
    }

    df_results = pd.DataFrame([results_row])
    df_results.to_csv(results_file, index=False)

    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "config": stem,
        "stats": results_row,
    }


def _sort_key(row):
    match = _CONFIG_PATTERN.match(row["config"])
    if match is None:
        return ("", "", (3, 0.0), row["config"])
    eps = match.group("epsilon")
    eps_sort = (1, 0.0) if eps is None else (2, -float(eps))
    return (match.group("dataset"), match.group("model"), eps_sort, row["config"])


def main():
    parser = argparse.ArgumentParser(
        description="Tabular Record Autocompletion Verbatim Memorization Test"
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="Path to specific config JSON. If omitted, evaluates all configs.",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=DEFAULT_FRACTION,
        help="Prefix fraction of the record to provide (default: 0.50)",
    )
    parser.add_argument(
        "-n",
        "--samples",
        type=int,
        default=DEFAULT_TARGET_N,
        help="Number of records to sample per split (default: 1000)",
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=32,
        help="Batch size (default: 32)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed (default: 42)",
    )

    args = parser.parse_args()

    print("===========================| Verbatim started...\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.config:
        config_files = [Path(args.config)]
    else:
        config_files = sorted(CONFIGS_DIR.glob("*.json"))

    if not config_files:
        print(f"  {'configs':<22}: none found in {CONFIGS_DIR}")
        sys.exit(1)

    print(f"  {'configs':<22}: {len(config_files)}")

    all_results = []
    for cfg in config_files:
        try:
            res = run_evaluation(
                config_path=cfg,
                fraction=args.fraction,
                target_n=args.samples,
                batch_size=args.batch_size,
                seed=args.seed,
            )
            all_results.append(res["stats"])
        except Exception as e:
            print(f"  {'error':<22}: {cfg.name}: {e}")

    if len(all_results) > 1:
        all_results.sort(key=_sort_key)
        global_csv = RESULTS_DIR / "verbatim_results.csv"
        df_all = pd.DataFrame(all_results)
        df_all.to_csv(global_csv, index=False)
        print(f"  {'saved':<22}: {global_csv}")

    print("\n===========================| Verbatim completed.")


if __name__ == "__main__":
    main()
