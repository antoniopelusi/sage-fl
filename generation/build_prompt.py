# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json
import random

from .template import render


def run(ctx):
    """
    Run the BuildPrompt stage, building the prompt state in the context.

    Delegates to `_build_prompt` and prints the number of required fields.
    """
    print("===========================| BuildPrompt started...\n")

    _build_prompt(ctx)

    print(f"  {'fields':<16}: {len(ctx.required_fields)}")

    print("\n===========================| BuildPrompt completed.")


def _build_prompt(ctx):
    """
    Build all prompt texts and field statistics on the context.

    Rejects a `few_shot` larger than the training set, then sets `ctx.field_stats`,
    `ctx.user_prompt`, `ctx.gen_user_prompt` (with extra constraints) and `ctx.prompt_text`,
    and finally validates the autofill configuration.
    """
    few_shot = ctx.config["generation"]["few_shot"]
    if few_shot is not None and few_shot > len(ctx.train_records):
        raise ValueError(
            f"config.generation.few_shot ({few_shot}) exceeds the training set size ({len(ctx.train_records)})"
        )
    ctx.field_stats = _compute_field_stats(ctx)
    ctx.user_prompt = ctx.prompt_user + _build_schema_block(ctx) + "\n"
    ctx.gen_user_prompt = (
        ctx.prompt_user + _build_schema_block(ctx, include_extra=True) + "\n"
    )
    ctx.prompt_text = _build_prompt_text(ctx)
    _validate_autofill(ctx)


def _compute_field_stats(ctx):
    """
    Compute the allowed range or categories of each required field.

    For int/float fields uses the configured two-value range, or the min/max of the training
    values when the range is not a pair; None gives an empty entry. For str fields uses the
    configured categories, or the sorted distinct training values when the list is empty.
    """
    stats = {}
    for fname, ftype in ctx.required_fields.items():
        range_cfg = ctx.config["dataset"]["fields"][fname]["range"]
        values = [r[fname] for r in ctx.train_records if r.get(fname) is not None]
        if ftype in (int, float):
            if range_cfg is None:
                stats[fname] = {}
            elif len(range_cfg) == 2:
                lo, hi = range_cfg
                stats[fname] = {
                    "range": (
                        int(lo) if ftype is int else round(float(lo), 4),
                        int(hi) if ftype is int else round(float(hi), 4),
                    )
                }
            else:
                if values:
                    lo, hi = min(values), max(values)
                    stats[fname] = {
                        "range": (
                            int(lo) if ftype is int else round(float(lo), 4),
                            int(hi) if ftype is int else round(float(hi), 4),
                        )
                    }
        elif ftype is str and range_cfg:
            stats[fname] = {"categories": list(range_cfg)}
        elif ftype is str and range_cfg is not None and values:
            stats[fname] = {"categories": sorted(set(values))}
    return stats


def _build_schema_block(ctx, include_extra=False):
    """
    Return the markdown schema and constraints block of the prompt.

    Emits a table with type, nullability and allowed values per field, listing categories only
    up to `max_categories_to_list`, followed by the constraints. The configured extra
    constraints are appended only when `include_extra` is true.
    """
    max_cats = ctx.config["prompt"]["max_categories_to_list"]
    lines = [
        "",
        "# SCHEMA",
        "| Field | Type | Nullable | Allowed values |",
        "|-------|------|----------|----------------|",
    ]
    for fname, ftype in ctx.required_fields.items():
        info = ctx.field_stats.get(fname, {})
        if "range" in info:
            allowed = f"[{info['range'][0]}, {info['range'][1]}]"
        elif "categories" in info:
            cats = info["categories"]
            allowed = (
                ", ".join(map(str, cats))
                if len(cats) <= max_cats
                else "(unconstrained)"
            )
        else:
            allowed = "(unconstrained)"
        lines.append(
            f"| {fname} | {ftype.__name__} | {'yes' if fname in ctx.nullable_fields else 'no'} | {allowed} |"
        )
    all_constraints = list(ctx.prompt_constraints)
    if include_extra:
        extra = ctx.config["generation"]["extra_constraints"] or []
        all_constraints.extend(extra)
    constraints_block = "\n# CONSTRAINTS\n" + "\n".join(
        f"- {c}" for c in all_constraints
    )
    return "\n".join(lines) + constraints_block


def build_few_shot_prompt_text(ctx):
    """
    Return the prompt text with a fresh random few-shot examples section.

    Samples `few_shot` training records, renders each as indented JSON between the assistant
    prefix and suffix, and passes the examples to `_build_prompt_text`.
    """
    records = random.sample(ctx.train_records, ctx.config["generation"]["few_shot"])
    examples = "\n# EXAMPLES\n" + "\n".join(
        ctx.prompt_assistant_prefix
        + json.dumps(r, ensure_ascii=False, indent=2)
        + ctx.prompt_assistant_suffix
        for r in records
    )
    return _build_prompt_text(ctx, examples + "\n")


def _build_prompt_text(ctx, examples=""):
    """
    Return the chat-templated prompt text ending with the assistant prefix.

    Builds system, user (generation prompt plus examples) and assistant-prefix messages and
    renders them so that the final assistant message is continued rather than closed.
    """
    messages = [
        {"role": "system", "content": ctx.prompt_system},
        {"role": "user", "content": ctx.gen_user_prompt + examples},
        {"role": "assistant", "content": ctx.prompt_assistant_prefix},
    ]
    return render(
        ctx, messages, add_generation_prompt=False, continue_final_message=True
    )


def _validate_autofill(ctx):
    """
    Check that the configured autofill values lie within the dataset values.

    Compares each value against the field range or category list in `ctx.field_stats` and
    raises ValueError listing the offending values.
    """
    for fname, value in (ctx.config["generation"]["autofill"] or {}).items():
        info = ctx.field_stats.get(fname, {})
        values = value if isinstance(value, list) else [value]
        if "range" in info:
            lo, hi = info["range"]
            bad = [v for v in values if not lo <= v <= hi]
        else:
            bad = [v for v in values if v not in info.get("categories", values)]
        if bad:
            raise ValueError(
                f"config.generation.autofill['{fname}'] is outside the dataset values: {bad}"
            )
