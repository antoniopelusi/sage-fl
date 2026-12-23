# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import random
import time
from collections import deque

import pandas as pd
import torch
from tqdm.auto import tqdm

from . import device as gpu
from .build_prompt import build_few_shot_prompt_text


def run(ctx):
    """
    Run the Generate stage, producing the synthetic records if missing.

    If the synthetic JSON file exists it is reused, and the CSV is rebuilt from its records when
    absent; otherwise `_generate_records` creates both files.
    """
    print("===========================| Generate started...\n")

    if ctx.synthetic_file.exists():
        print(f"  {'synthetic':<16}: {'found'}")
        if not ctx.synthetic_csv_file.exists():
            raw = json.loads(ctx.synthetic_file.read_text(encoding="utf-8"))
            _save_csv(ctx, raw["records"])
    else:
        print(f"  {'synthetic':<16}: {'not found'}")
        _generate_records(ctx)

    print("\n===========================| Generate completed.")


def _generate_records(ctx):
    """
    Generate synthetic records in batches until `ctx.num_samples` valid ones exist.

    Each batch samples the model from the prompt plus a prefill (autofill or autocompletion),
    parses the JSON responses and keeps those passing `_check_record`; rejected ones are logged
    as discarded and their queued prefill is requeued. Progress is checkpointed to disk
    periodically through `_save_synthetic`, with a final save at the end.
    """
    ctx.tokenizer.padding_side = "left"
    ctx.model.eval()
    synt_records, discarded = [], []
    config_snapshot = copy.deepcopy(ctx.config)
    seen_signatures = {_record_signature(ctx, r) for r in ctx.previous_records}
    train_signatures = {_record_signature(ctx, r) for r in ctx.train_records}
    device = next(ctx.model.parameters()).device
    target = ctx.num_samples
    checkpoint_every = max(1, ctx.config["generation"]["inference_batch_size"] * 10)
    filter_original = ctx.config["generation"]["filter_original_duplicates"]
    filter_synthetic = ctx.config["generation"]["filter_synthetic_duplicates"]
    few_shot = ctx.config["generation"]["few_shot"]
    prefill_queue = _build_prefill_queue(ctx)

    gpu.reset_peak_memory()

    with (
        torch.inference_mode(),
        tqdm(
            total=target,
            desc=f"  {'generating':<16}",
            unit="rec",
            bar_format="{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
            ncols=1000,
        ) as pbar,
    ):
        while len(synt_records) < target:
            current_batch_size = min(
                ctx.config["generation"]["inference_batch_size"],
                target - len(synt_records),
            )
            if prefill_queue is None:
                prefills = [_build_prefill(ctx) for _ in range(current_batch_size)]
            else:
                prefills = [prefill_queue.popleft() for _ in range(current_batch_size)]
            prompt_text = (
                ctx.prompt_text if few_shot is None else build_few_shot_prompt_text(ctx)
            )
            batched_tokens = ctx.tokenizer(
                [prompt_text + prefill for prefill in prefills],
                return_tensors="pt",
                padding=True,
            ).to(device)
            prompt_len = batched_tokens["input_ids"].shape[1]
            out = ctx.model.generate(
                **batched_tokens,
                max_new_tokens=ctx.config["generation"]["max_new_tokens"],
                temperature=ctx.config["generation"]["temperature"],
                top_p=ctx.config["generation"]["top_p"],
                do_sample=True,
                repetition_penalty=ctx.config["generation"]["repetition_penalty"],
                stop_strings=[ctx.prompt_assistant_suffix.strip()],
                tokenizer=ctx.tokenizer,
                pad_token_id=ctx.tokenizer.eos_token_id,
            )
            decoded = out[:, prompt_len:].cpu()
            del out
            gpu.empty_cache()
            responses = ctx.tokenizer.batch_decode(decoded, skip_special_tokens=True)
            for prefill, response in zip(prefills, responses):
                response = (prefill + response).strip()
                parsed = _parse_json_response(ctx, response)
                if parsed is None:
                    discarded.append({"reason": "parse_error", "record": response})
                    if prefill_queue is not None:
                        prefill_queue.append(prefill)
                    continue
                reason = _check_record(
                    ctx,
                    parsed,
                    train_signatures,
                    seen_signatures,
                    filter_original,
                    filter_synthetic,
                )
                if reason is None:
                    synt_records.append(parsed)
                    seen_signatures.add(_record_signature(ctx, parsed))
                    if len(synt_records) >= target:
                        break
                else:
                    discarded.append({"reason": reason, "record": response})
                    if prefill_queue is not None:
                        prefill_queue.append(prefill)
            pbar.update(len(synt_records) - pbar.n)
            pbar.set_postfix(
                valid=len(synt_records), failed=len(discarded), vram=gpu.vram()
            )
            if (
                len(synt_records) > 0 and len(synt_records) % checkpoint_every == 0
            ) or len(synt_records) >= target:
                _save_synthetic(ctx, config_snapshot, synt_records, discarded)

    _save_synthetic(ctx, config_snapshot, synt_records, discarded)


def _build_prefill_queue(ctx):
    """
    Build the queue of per-record prefills for autocompletion mode.

    Returns None when autocompletion is disabled. Otherwise, for each train or test record,
    serializes all fields except the trailing ones to be generated as an unclosed JSON prefix.
    """
    autocompletion = ctx.config["generation"]["autocompletion"]
    if autocompletion is None:
        return None
    ((source, names),) = autocompletion.items()
    records = ctx.train_records if source == "train" else ctx.test_records
    prefix_fields = list(ctx.required_fields)[: -len(names)]
    return deque(
        json.dumps({f: r[f] for f in prefix_fields}, ensure_ascii=False)[:-1] + ","
        for r in records
    )


def _build_prefill(ctx):
    """
    Return a random autofill prefill as an unclosed JSON object prefix.

    Returns an empty string when autofill is disabled. Otherwise draws a value for each
    autofilled field with `_draw_autofill`, using a random training record as reference.
    """
    autofill = ctx.config["generation"]["autofill"]
    if autofill is None:
        return ""
    row = random.choice(ctx.train_records)
    values = {
        fname: _draw_autofill(ctx.required_fields[fname], spec, row[fname])
        for fname, spec in autofill.items()
    }
    return json.dumps(values, ensure_ascii=False)[:-1] + ","


def _draw_autofill(ftype, spec, train_value):
    """
    Draw the value of one autofilled field from its specification.

    A non-list spec is cast to the field type, an empty list keeps the training value, and a
    list gives a random choice for str, a random integer in range for int, or a random float
    in range rounded to 4 decimals otherwise.
    """
    if not isinstance(spec, list):
        return ftype(spec)
    if not spec:
        return train_value
    if ftype is str:
        return random.choice(spec)
    if ftype is int:
        return random.randint(*spec)
    return round(random.uniform(*spec), 4)


def _save_synthetic(ctx, config_snapshot, synt_records, discarded):
    """
    Write the synthetic results to the JSON and CSV output files.

    Dumps config snapshot, derived values, records, discarded entries and elapsed seconds to
    `ctx.synthetic_file`, then writes the records to CSV via `_save_csv`.
    """
    ctx.synthetic_file.write_text(
        json.dumps(
            {
                "config": config_snapshot,
                "derived": ctx.derived,
                "records": synt_records,
                "discarded": discarded,
                "timing": {"seconds": round(time.perf_counter() - ctx.started, 2)},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _save_csv(ctx, synt_records)


def _save_csv(ctx, synt_records):
    """
    Write the synthetic records to `ctx.synthetic_csv_file`.

    Builds a DataFrame with the required fields as columns, converts float fields to float
    while keeping nulls, and saves it without the index.
    """
    df = pd.DataFrame(synt_records, columns=list(ctx.required_fields), dtype=object)
    for fname, ftype in ctx.required_fields.items():
        if ftype is float:
            df[fname] = df[fname].map(lambda v: None if v is None else float(v))
    df.to_csv(ctx.synthetic_csv_file, index=False)


def _record_signature(ctx, record):
    """
    Return a hashable signature identifying a record.

    The signature is the tuple of the string values of the required fields, in field order.
    """
    return tuple(str(record.get(f)) for f in ctx.required_fields)


def _is_valid_record(ctx, record):
    """
    Return whether a record matches the required schema.

    The record must be a dict with exactly the required keys; each value must be non-empty and
    of the field type (ints allowed for floats), and None is allowed only for nullable fields.
    """
    if not isinstance(record, dict):
        return False
    if set(record.keys()) != set(ctx.required_fields.keys()):
        return False
    for fname, ftype in ctx.required_fields.items():
        value = record.get(fname)
        if value is None:
            if fname in ctx.nullable_fields:
                continue
            return False
        if isinstance(value, str) and not value.strip():
            return False
        if not isinstance(value, ftype):
            if ftype is float and isinstance(value, int):
                continue
            return False
    return True


def _parse_json_response(ctx, text):
    """
    Parse the model response into a JSON value, or return None if invalid.

    Strips the assistant prefix, cuts the text at the first assistant suffix, then decodes
    the remainder with `json.loads`.
    """
    prefix = ctx.prompt_assistant_prefix.strip()
    suffix = ctx.prompt_assistant_suffix.strip()
    content = text.strip().removeprefix(prefix)
    content = content.split(suffix)[0].strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def _check_record(
    ctx, record, train_signatures, seen_signatures, filter_original, filter_synthetic
):
    """
    Return the discard reason for a record, or None if it is acceptable.

    Checks in order: schema validity, duplicates of train or earlier synthetic records (when
    the filters are enabled), numeric values within range, and categorical values within the
    allowed categories. Null values skip the range and category checks.
    """
    if not _is_valid_record(ctx, record):
        return "schema_invalid"
    sig = _record_signature(ctx, record)
    if filter_original and sig in train_signatures:
        return "duplicate_original"
    if filter_synthetic and sig in seen_signatures:
        return "duplicate_synthetic"
    for fname, ftype in ctx.required_fields.items():
        if ftype is str:
            continue
        value = record[fname]
        if value is None:
            continue
        lo, hi = ctx.field_stats.get(fname, {}).get("range", (None, None))
        if lo is not None and not (lo <= value <= hi):
            return "numerical_out_of_range"
    for fname, ftype in ctx.required_fields.items():
        if ftype is not str:
            continue
        value = record[fname]
        if value is None:
            continue
        cats = ctx.field_stats.get(fname, {}).get("categories")
        if cats is not None and value not in cats:
            return "categorical_out_of_domain"
    return None
