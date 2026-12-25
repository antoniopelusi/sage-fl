#!/usr/bin/env python3
import argparse
import gc
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftConfig, PeftModel
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_MAX_SAMPLES = 5000
DEFAULT_MAX_CATEGORIES = 10
SEED = 42
BATCH_SIZE = 16

TARGET_FIELDS = ["goal", "adv_prompt"]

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
        try:
            num = float(value)
            return None if np.isnan(num) else int(num)
        except (TypeError, ValueError):
            return None


def infer_fields_config(df_train, max_categories_to_list=DEFAULT_MAX_CATEGORIES):
    """
    Infers field types, ranges/categories, and nullability directly from training DataFrame.
    """
    fields_cfg = {}
    for col in df_train.columns:
        series = df_train[col]
        # Check nullability
        null_mask = series.isna() | series.astype(str).str.strip().str.lower().isin(_NULL_STRINGS)
        nullable = bool(null_mask.any())
        non_null_vals = series[~null_mask]

        if len(non_null_vals) == 0:
            fields_cfg[col] = {
                "type": "str",
                "nullable": True,
                "range": None,
            }
            continue

        # Try int conversion
        num_series = pd.to_numeric(pd.Series(non_null_vals.values), errors="coerce")
        if not num_series.isna().any() and (num_series % 1 == 0).all():
            int_vals = num_series.astype(int)
            fields_cfg[col] = {
                "type": "int",
                "nullable": nullable,
                "range": [int(int_vals.min()), int(int_vals.max())],
            }
            continue

        # Try float conversion
        if not num_series.isna().any():
            fields_cfg[col] = {
                "type": "float",
                "nullable": nullable,
                "range": [round(float(num_series.min()), 4), round(float(num_series.max()), 4)],
            }
            continue

        # String / categorical
        str_vals = sorted(set(non_null_vals.astype(str).tolist()))
        fields_cfg[col] = {
            "type": "str",
            "nullable": nullable,
            "range": str_vals if len(str_vals) <= max_categories_to_list else None,
        }

    return fields_cfg


def read_and_clean_records(path, fields_cfg):
    """
    Reads a CSV dataset and formats each field according to fields_cfg.
    """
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
            null_mask = null_mask | df[col].astype(str).str.strip().str.lower().isin(_NULL_STRINGS)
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


def build_schema_block(fields_cfg, train_records, max_cats=DEFAULT_MAX_CATEGORIES):
    """
    Builds the markdown schema block for the prompt.
    """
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


def compute_batch_loss(model, tokenizer, texts, b_recs, device, target_fields=TARGET_FIELDS):
    tokenizer.padding_side = "right"
    try:
        enc = tokenizer(
            texts,
            add_special_tokens=False,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.offset_mapping.cpu().numpy()
        has_offsets = True
    except Exception:
        enc = tokenizer(
            texts,
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
        has_offsets = False

    input_ids = enc.input_ids.to(device)
    attention_mask = (input_ids != tokenizer.pad_token_id).long()
    labels = torch.full_like(input_ids, -100)

    for b_idx, (rec, text) in enumerate(zip(b_recs, texts)):
        prefix_pos = text.rfind(PROMPT_ASSISTANT_PREFIX)
        if prefix_pos == -1:
            prefix_pos = 0

        target_spans = []
        for field in target_fields:
            if field in rec and rec[field] is not None:
                key_pattern = f'"{field}"'
                key_pos = text.find(key_pattern, prefix_pos)
                if key_pos != -1:
                    colon_pos = text.find(":", key_pos + len(key_pattern))
                    val_str = json.dumps(rec[field], ensure_ascii=False)
                    val_pos = text.find(val_str, colon_pos)
                    if val_pos != -1:
                        target_spans.append((val_pos, val_pos + len(val_str)))

        if has_offsets and target_spans:
            seq_offsets = offsets[b_idx]
            for start, end in target_spans:
                for t_idx, (s, e) in enumerate(seq_offsets):
                    if s < end and e > start and attention_mask[b_idx, t_idx] == 1:
                        labels[b_idx, t_idx] = input_ids[b_idx, t_idx]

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


def resolve_base_model_name(adapter_path, base_model=None):
    if base_model:
        return base_model

    # 1. Prova a leggere da file locale adapter_config.json
    adapter_p = Path(adapter_path)
    adapter_cfg_file = adapter_p / "adapter_config.json"
    if adapter_cfg_file.exists():
        try:
            with open(adapter_cfg_file, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                base_model_name = cfg.get("base_model_name_or_path")
                if base_model_name:
                    return base_model_name
        except Exception:
            pass

    # 2. Prova tramite PeftConfig (funziona anche per repo Hugging Face Hub)
    try:
        peft_cfg = PeftConfig.from_pretrained(adapter_path)
        if peft_cfg.base_model_name_or_path:
            return peft_cfg.base_model_name_or_path
    except Exception:
        pass

    raise ValueError(
        f"Impossibile rilevare automaticamente il modello base da '{adapter_path}'. "
        "Specificare esplicitamente --base-model (es. --base-model Qwen/Qwen3.5-2B)."
    )


def run_custom_lossmia(
    adapter_path,
    train_path,
    test_path,
    base_model=None,
    output_dir=None,
    max_samples=DEFAULT_MAX_SAMPLES,
    batch_size=BATCH_SIZE,
    thinking=False,
):
    train_path = Path(train_path)
    test_path = Path(test_path)

    if not train_path.exists():
        raise FileNotFoundError(f"Train CSV not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test CSV not found: {test_path}")

    if output_dir is None:
        adapter_name = Path(adapter_path).name.rstrip("/\\")
        output_dir = DEFAULT_RESULTS_DIR / adapter_name

    base_model_name = resolve_base_model_name(adapter_path, base_model)
    print(f"  {'base_model':<22}: {base_model_name}")
    print(f"  {'adapter':<22}: {adapter_path}")
    print(f"  {'train_data':<22}: {train_path}")
    print(f"  {'test_data':<22}: {test_path}")
    print(f"  {'target_fields':<22}: {', '.join(TARGET_FIELDS)}")
    print(f"  {'output_dir':<22}: {output_dir}")

    # Read train df to infer schema
    df_raw_train = pd.read_csv(train_path, dtype=object, keep_default_na=False, na_values=[""])
    fields_cfg = infer_fields_config(df_raw_train)

    train_records = read_and_clean_records(train_path, fields_cfg)
    holdout_records = read_and_clean_records(test_path, fields_cfg)

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    target_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=dtype,
        device_map=device if device == "cuda" else None,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    if adapter_path and Path(adapter_path).exists():
        target_model = PeftModel.from_pretrained(target_model, adapter_path)
    target_model.eval()

    schema_block = build_schema_block(fields_cfg, train_records)
    user_prompt = PROMPT_USER_PREFIX + schema_block + "\n"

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
        effective_batch = batch_size if device == "cuda" else min(batch_size, 16)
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
                target_model, tokenizer, b_texts, b_recs, device, target_fields=TARGET_FIELDS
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

    metrics = compute_metrics(y_true, scores_loss)

    if output_dir:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        csv_file = out_p / "results.csv"
        pd.DataFrame(rows).to_csv(csv_file, index=False)
        metrics_file = out_p / "metrics.json"
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"  {'saved':<22}: {csv_file}")
        print(f"  {'saved':<22}: {metrics_file}")

    del target_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Run Loss-based Membership Inference Attack (Loss-MIA) with adapter and train/test datasets."
    )
    parser.add_argument(
        "--adapter",
        type=str,
        required=True,
        help="Path or HF repo id to the trained PEFT/LoRA adapter directory.",
    )
    parser.add_argument(
        "--train",
        type=str,
        required=True,
        help="Path to the training CSV dataset (members, label 1).",
    )
    parser.add_argument(
        "--test",
        type=str,
        required=True,
        help="Path to the holdout/test CSV dataset (non-members, label 0).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Base model name/path (optional: if omitted, automatically read from adapter_config.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save results.csv and metrics.json (default: temp/pipeline_extra/loss-mia/results/<adapter_name>).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=DEFAULT_MAX_SAMPLES,
        help=f"Max samples to evaluate per group (default: {DEFAULT_MAX_SAMPLES}). Use 0 for all.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Batch size for loss computation (default: {BATCH_SIZE}).",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable thinking mode in chat template if supported by model.",
    )

    args = parser.parse_args()

    print("===========================| LossMIA Custom started...\n")
    max_samples = args.max_samples if args.max_samples > 0 else None
    metrics = run_custom_lossmia(
        adapter_path=args.adapter,
        train_path=args.train,
        test_path=args.test,
        base_model=args.base_model,
        output_dir=args.output_dir,
        max_samples=max_samples,
        batch_size=args.batch_size,
        thinking=args.thinking,
    )

    print("\n---------------------------| Results:")
    print(f"  {'ROC-AUC':<22}: {metrics['auc']:.4f}")
    print(f"  {'TPR @ 1.0% FPR':<22}: {metrics['tpr_1']:.4f}")
    print(f"  {'TPR @ 0.1% FPR':<22}: {metrics['tpr_01']:.4f}")
    print(f"  {'Accuracy (opt thresh)':<22}: {metrics['accuracy']:.4f}")
    print("\n===========================| LossMIA Custom completed.")


if __name__ == "__main__":
    main()
