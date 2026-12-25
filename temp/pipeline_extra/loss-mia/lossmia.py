#!/usr/bin/env python3
import gc
import json
import random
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
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

CONFIGS_DIR = PROJECT_ROOT / "configs"
INPUT_DATA_DIR = PROJECT_ROOT / "data"
DATASETS_DIR = INPUT_DATA_DIR / "datasets"
ADAPTERS_DIR = INPUT_DATA_DIR / "adapters"
RESULTS_DIR = EXTRA_ROOT / "data" / "results" / "loss-mia"

DEFAULT_MAX_SAMPLES = 1000
SEED = 42
BATCH_SIZE = 16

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

_NULL_STRINGS = {"nan", "none", "null", "na", "n/a", ""}


def _to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        number = pd.to_numeric(value, errors="coerce")
        return None if pd.isna(number) else int(number)


def read_records(path, fields_cfg):
    df = pd.read_csv(path, dtype=object, keep_default_na=False, na_values=[""])
    keep = set(fields_cfg.keys())
    df = df.drop(columns=[c for c in df.columns if c not in keep])
    for col in keep:
        if col not in df.columns:
            df[col] = None
    for col, fcfg in fields_cfg.items():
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
    return df.astype(object).where(df.notna(), None).to_dict("records")


def build_schema_block(config, train_records):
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


def _apply_chat_template(tokenizer, messages, add_generation_prompt, thinking):
    extra_kwargs = {}
    if thinking is not None:
        extra_kwargs["enable_thinking"] = thinking
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **extra_kwargs,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def compute_prompt_len(user_prompt, tokenizer, thinking=None):
    prompt_msgs = [
        {"role": "system", "content": PROMPT_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = (
        _apply_chat_template(tokenizer, prompt_msgs, True, thinking)
        + PROMPT_ASSISTANT_PREFIX
    )
    return len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])


def serialize_record_to_text(record, user_prompt, tokenizer, thinking=None):
    completion = (
        PROMPT_ASSISTANT_PREFIX + json.dumps(record, ensure_ascii=False) + "\n```"
    )
    full_msgs = [
        {"role": "system", "content": PROMPT_SYSTEM},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": completion},
    ]
    extra_kwargs = {}
    if thinking is not None:
        extra_kwargs["enable_thinking"] = thinking

    try:
        full_text = tokenizer.apply_chat_template(
            full_msgs,
            tokenize=False,
            add_generation_prompt=False,
            **extra_kwargs,
        )
    except TypeError:
        full_text = tokenizer.apply_chat_template(
            full_msgs,
            tokenize=False,
            add_generation_prompt=False,
        )
    return full_text


def compute_batch_loss(model, tokenizer, texts, prompt_len, device):
    tokenizer.padding_side = "right"
    enc = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")
    input_ids = enc.input_ids.to(device)
    attention_mask = (input_ids != tokenizer.pad_token_id).long()
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100
    labels[attention_mask == 0] = -100

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        valid = shift_labels != -100

        token_losses = torch.zeros(
            shift_labels.shape, dtype=torch.float32, device=shift_labels.device
        )
        token_losses[valid] = torch.nn.functional.cross_entropy(
            shift_logits[valid].float(),
            shift_labels[valid],
            reduction="none",
        )
        n_tokens = valid.sum(dim=1)
        mean_losses = token_losses.sum(dim=1) / n_tokens.clamp(min=1)

    return mean_losses.cpu().tolist(), n_tokens.cpu().tolist()


def compute_metrics(y_true, y_scores):
    auc = roc_auc_score(y_true, y_scores)
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)

    idx_1fpr = np.argmin(np.abs(fpr - 0.01))
    tpr_1 = float(tpr[idx_1fpr])

    idx_01fpr = np.argmin(np.abs(fpr - 0.001))
    tpr_01 = float(tpr[idx_01fpr])

    opt_idx = np.argmax(tpr - fpr)
    best_thresh = thresholds[opt_idx]
    preds = (np.array(y_scores) >= best_thresh).astype(int)
    acc = float(accuracy_score(y_true, preds))

    return {
        "auc": float(auc),
        "tpr_1": tpr_1,
        "tpr_01": tpr_01,
        "accuracy": acc,
    }


def evaluate_lossmia_config(config_path, max_samples=DEFAULT_MAX_SAMPLES):
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = CONFIGS_DIR / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    stem = config_path.stem
    ds_base = config["dataset"]["name"].split("/")[-1]
    out_dir = RESULTS_DIR / stem
    csv_file = out_dir / "results.csv"

    if csv_file.exists():
        try:
            df_existing = pd.read_csv(csv_file)
            if (
                not df_existing.empty
                and "label" in df_existing.columns
                and "loss_score" in df_existing.columns
                and "n_tokens" in df_existing.columns
            ):
                y_true = df_existing["label"].values
                loss_m = compute_metrics(y_true, df_existing["loss_score"].values)
                return {
                    "config": stem,
                    "dataset": ds_base.upper(),
                    "dp_epsilon": str(config["dp"]["epsilon"]),
                    "loss_auc": f"{loss_m['auc']:.4f}",
                    "out_dir": str(out_dir),
                }
        except Exception:
            pass

    train_path = DATASETS_DIR / f"{ds_base}_train.csv"
    holdout_path = DATASETS_DIR / f"{ds_base}_test.csv"

    if not train_path.exists() or not holdout_path.exists():
        raise FileNotFoundError(f"Datasets missing for {ds_base}")

    fields_cfg = config["dataset"]["fields"]
    train_records = read_records(train_path, fields_cfg)
    holdout_records = read_records(holdout_path, fields_cfg)

    model_name = config["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    target_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device if device == "cuda" else None,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    adapter_path = ADAPTERS_DIR / f"{stem}_adapter"
    if adapter_path.exists():
        target_model = PeftModel.from_pretrained(target_model, adapter_path)
    target_model.eval()

    thinking = config["generation"]["thinking"]
    schema_block = build_schema_block(config, train_records)
    user_prompt = PROMPT_USER_PREFIX + schema_block + "\n"
    prompt_len = compute_prompt_len(user_prompt, tokenizer, thinking)

    rng = random.Random(SEED)
    sample_train = (
        rng.sample(train_records, min(max_samples, len(train_records)))
        if max_samples
        else train_records
    )
    sample_holdout = (
        rng.sample(holdout_records, min(max_samples, len(holdout_records)))
        if max_samples
        else holdout_records
    )

    rows = []
    y_true = []
    scores_loss = []

    for group, records, label in [
        ("member", sample_train, 1),
        ("non_member", sample_holdout, 0),
    ]:
        effective_batch = BATCH_SIZE if device == "cuda" else 16
        for b_start in tqdm(
            range(0, len(records), effective_batch),
            desc=f"  {'loss-mia ' + group:<22}",
            bar_format="{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
            ncols=1000,
            leave=False,
        ):
            b_recs = records[b_start : b_start + effective_batch]
            b_texts = [
                serialize_record_to_text(r, user_prompt, tokenizer, thinking)
                for r in b_recs
            ]

            t_losses, t_counts = compute_batch_loss(
                target_model, tokenizer, b_texts, prompt_len, device
            )

            for idx_in_b, (t_loss, n_tok) in enumerate(zip(t_losses, t_counts)):
                rec_idx = b_start + idx_in_b
                loss_score = -t_loss

                y_true.append(label)
                scores_loss.append(loss_score)

                rows.append(
                    {
                        "group": group,
                        "label": label,
                        "sample_id": rec_idx,
                        "n_tokens": n_tok,
                        "target_loss": t_loss,
                        "loss_score": loss_score,
                    }
                )

    loss_metrics = compute_metrics(y_true, scores_loss)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(csv_file, index=False)

    del target_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "config": stem,
        "dataset": ds_base.upper(),
        "dp_epsilon": str(config["dp"]["epsilon"]),
        "loss_auc": f"{loss_metrics['auc']:.4f}",
        "out_dir": str(out_dir),
    }


def _sort_key(row):
    match = _CONFIG_PATTERN.match(row["config"])
    if match is None:
        return ("", "", (3, 0.0), row["config"])
    eps = match.group("epsilon")
    eps_sort = (1, 0.0) if eps is None else (2, -float(eps))
    return (match.group("dataset"), match.group("model"), eps_sort, row["config"])


def main():
    print("===========================| LossMIA started...\n")

    if len(sys.argv) > 1:
        target_path = Path(sys.argv[1])
        if not target_path.is_absolute() and (CONFIGS_DIR / target_path).exists():
            target_path = CONFIGS_DIR / target_path
        configs = [target_path]
    else:
        configs = sorted(CONFIGS_DIR.glob("*.json"))

    if not configs:
        print(f"  {'configs':<22}: none found")
        print("\n===========================| LossMIA completed.")
        return

    print(f"  {'configs':<22}: {len(configs)}")

    results = []
    for cfg in configs:
        try:
            res = evaluate_lossmia_config(cfg)
            print(f"  {'done':<22}: {res['config']}  (loss_auc={res['loss_auc']})")
            results.append(res)
        except Exception as e:
            print(f"  {'error':<22}: {cfg.name}: {e}")

    results.sort(key=_sort_key)
    df_results = pd.DataFrame(results)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "lossmia_results.csv"
    df_results.to_csv(out_csv, index=False)
    print(f"  {'saved':<22}: {out_csv}")

    print("\n===========================| LossMIA completed.")


if __name__ == "__main__":
    main()
