# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json
import math
import random
from types import SimpleNamespace

import torch
from datasets import Dataset, disable_progress_bars, enable_progress_bars
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .template import render

RDP_ALPHAS = [
    1.01,
    1.02,
    1.05,
    1.1,
    1.2,
    1.3,
    1.4,
    1.5,
    1.7,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
    4.5,
    5.0,
    5.5,
    6.0,
    7.0,
    8.0,
    9.0,
    10.0,
    16.0,
    32.0,
    64.0,
    128.0,
    256.0,
    512.0,
    1024.0,
    2048.0,
    4096.0,
    8192.0,
    16384.0,
    32768.0,
    65536.0,
    131072.0,
]


def run(ctx):
    """
    Run the fine-tuning setup stage.

    Prints the start banner, initializes the fine-tuning state on ctx, sets up the adapter
    and training objects, then prints the completion banner.
    """
    print("===========================| SetupFinetuning started...\n")

    _init_finetuning_state(ctx)
    _setup_adapter_and_training(ctx)

    print("\n===========================| SetupFinetuning completed.")


def _init_finetuning_state(ctx):
    """
    Initialize the fine-tuning attributes of ctx to their empty defaults.

    Sets ctx.skip_training to True when epochs is 0, and resets accumulation_steps,
    optimizer, dataloader, privacy_engine and the fl_* attributes to None, to be filled later.
    """
    ctx.skip_training = ctx.config["training"]["epochs"] == 0
    ctx.accumulation_steps = None
    ctx.optimizer = None
    ctx.dataloader = None
    ctx.privacy_engine = None
    ctx.fl_shards = None
    ctx.fl_sigmas = None
    ctx.fl_engines = None


def _setup_adapter_and_training(ctx):
    """
    Attach the LoRA adapter and prepare training when it is needed.

    Returns early (printing "disabled") when training is skipped. Otherwise it sets ctx.model
    and ctx.skip_training from _apply_lora and, if no adapter exists yet, calls
    _init_federated when training.fl is set, else _prepare_training.
    """
    if ctx.skip_training:
        print(f"  {'adapter':<16}: {'disabled':<18} (epochs=0)")
        return

    ctx.model, already_trained = _apply_lora(ctx)
    ctx.skip_training = already_trained
    if already_trained:
        print(f"  {'adapter':<16}: {'found'}")
    else:
        print(f"  {'adapter':<16}: {'not found'}")
        if ctx.config["training"]["fl"]:
            _init_federated(ctx)
        else:
            _prepare_training(ctx)


def _apply_lora(ctx):
    """
    Wrap the model with a LoRA adapter unless a trained one already exists.

    Returns (ctx.model, True) when the adapter directory is found. Otherwise, without DP, it
    enables gradient checkpointing and input grads, then returns the PEFT model built from
    the training LoRA settings together with False.
    """
    adapter_path = ctx.adapters_dir / f"{ctx.run_name}_adapter"
    if adapter_path.exists():
        return ctx.model, True
    if ctx.config["dp"]["epsilon"] is None:
        ctx.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        ctx.model.enable_input_require_grads()
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=ctx.config["training"]["lora_r"],
        lora_alpha=ctx.config["training"]["lora_alpha"],
        lora_dropout=ctx.config["training"]["lora_dropout"],
        target_modules=ctx.config["training"]["target_modules"],
    )
    return get_peft_model(ctx.model, peft_cfg), False


def _compute_max_seq_len(ctx):
    """
    Compute the token length used to pad and truncate training examples.

    Builds a worst-case record (longest category or text per string field, largest absolute
    bound per numeric field), renders it as a full chat and returns its token count plus
    prompt.seq_len_safety_margin.
    """
    worst = {}
    for fname, ftype in ctx.required_fields.items():
        info = ctx.field_stats.get(fname, {})
        if ftype is str:
            values = info.get("categories") or [
                r[fname] for r in ctx.train_records if r[fname] is not None
            ]
            worst[fname] = max(values, key=len, default="")
        else:
            lo, hi = info.get("range", (0, 0))
            worst[fname] = max(abs(lo), abs(hi))
    completion = (
        ctx.prompt_assistant_prefix
        + json.dumps(worst, ensure_ascii=False)
        + ctx.prompt_assistant_suffix
    )
    full_msgs = [
        {"role": "system", "content": ctx.prompt_system},
        {"role": "user", "content": ctx.user_prompt},
        {"role": "assistant", "content": completion},
    ]
    full_text = render(ctx, full_msgs, add_generation_prompt=False)
    ids = ctx.tokenizer(full_text, add_special_tokens=False)["input_ids"]
    return len(ids) + ctx.config["prompt"]["seq_len_safety_margin"]


def _compute_prompt_len(ctx):
    """
    Return the number of tokens of the prompt that precedes the completion.

    Renders the system and user messages with the generation prompt, appends the assistant
    prefix and counts the tokens of the result without special tokens.
    """
    prompt_msgs = [
        {"role": "system", "content": ctx.prompt_system},
        {"role": "user", "content": ctx.user_prompt},
    ]
    prompt_text = (
        render(ctx, prompt_msgs, add_generation_prompt=True)
        + ctx.prompt_assistant_prefix
    )
    return len(ctx.tokenizer(prompt_text, add_special_tokens=False)["input_ids"])


def _tokenize_batch(ctx, examples, max_seq_len, prompt_len):
    """
    Tokenize a batch of records into input_ids, attention_mask and labels.

    Each record is serialized as JSON into the assistant completion, rendered as a full chat
    and tokenized with padding and truncation to max_seq_len. Labels are -100 on the first
    prompt_len tokens and on padding, so the loss covers only the completion.
    """
    field_keys = list(examples.keys())
    n = len(examples[field_keys[0]])
    full_texts = []

    for i in range(n):
        example = {k: examples[k][i] for k in field_keys}
        completion = (
            ctx.prompt_assistant_prefix
            + json.dumps(example, ensure_ascii=False)
            + ctx.prompt_assistant_suffix
        )
        full_msgs = [
            {"role": "system", "content": ctx.prompt_system},
            {"role": "user", "content": ctx.user_prompt},
            {"role": "assistant", "content": completion},
        ]
        full_texts.append(render(ctx, full_msgs, add_generation_prompt=False))
    full_enc = ctx.tokenizer(
        full_texts,
        add_special_tokens=False,
        max_length=max_seq_len,
        padding="max_length",
        truncation=True,
    )["input_ids"]
    all_input_ids, all_masks, all_labels = [], [], []
    for full_ids in full_enc:
        mask = [1 if t != ctx.tokenizer.pad_token_id else 0 for t in full_ids]
        effective_prompt_len = min(prompt_len, len(full_ids))
        labels = [-100] * effective_prompt_len + full_ids[effective_prompt_len:]
        labels = [-100 if mask[i] == 0 else labels[i] for i in range(len(full_ids))]
        all_input_ids.append(full_ids)
        all_masks.append(mask)
        all_labels.append(labels)
    return {
        "input_ids": all_input_ids,
        "attention_mask": all_masks,
        "labels": all_labels,
    }


def _init_federated(ctx):
    """
    Split the training records into federated client shards and prepare DP state.

    Shuffles record indices with the generation seed and deals them round-robin into
    ctx.fl_shards. With DP enabled it also fills ctx.fl_sigmas with a per-shard RDP noise
    multiplier and ctx.fl_engines with a PrivacyEngine per client. Prints the shard sizes.
    """
    clients = ctx.config["training"]["fl"]
    order = list(range(len(ctx.train_records)))
    random.Random(ctx.config["generation"]["seed"]).shuffle(order)
    ctx.fl_shards = [
        [ctx.train_records[i] for i in order[k::clients]] for k in range(clients)
    ]
    ctx.fl_sigmas = [None] * clients
    ctx.fl_engines = [None] * clients
    if ctx.config["dp"]["epsilon"] is not None:
        from opacus import PrivacyEngine
        from opacus.accountants.utils import get_noise_multiplier

        epochs = ctx.config["training"]["epochs"]
        for k, shard in enumerate(ctx.fl_shards):
            steps_per_epoch = math.ceil(len(shard) / ctx.derived["batch_size"])
            ctx.fl_sigmas[k] = get_noise_multiplier(
                target_epsilon=ctx.config["dp"]["epsilon"],
                target_delta=ctx.derived["delta"],
                sample_rate=1 / steps_per_epoch,
                steps=epochs * steps_per_epoch,
                accountant="rdp",
                alphas=RDP_ALPHAS,
            )
            ctx.fl_engines[k] = PrivacyEngine(accountant="rdp")
    print(f"  {'shard sizes':<16}: {[len(s) for s in ctx.fl_shards]}")


def _prepare_training(ctx, records=None, noise_multiplier=None):
    """
    Tokenize the records and build the dataloader, optimizer and optional DP wrapping.

    Casts trainable parameters to float32, tokenizes ctx.train_records (or records) with a
    progress bar, and sets ctx.dataloader, accumulation_steps and the AdamW optimizer. With
    DP it makes the model, optimizer and loader private via Opacus (fixed noise_multiplier if
    given, else calibrated to epsilon), reusing ctx.privacy_engine when already set, and
    stores it back. It finally records sample_rate (DP only), sigma and max_seq_len in
    ctx.derived.
    """
    for p in ctx.model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
    ctx.tokenizer.padding_side = "right"
    dataset = Dataset.from_list(ctx.train_records if records is None else records)
    max_seq_len = _compute_max_seq_len(ctx)
    prompt_len = _compute_prompt_len(ctx)
    view = SimpleNamespace(
        tokenizer=ctx.tokenizer,
        config=ctx.config,
        prompt_system=ctx.prompt_system,
        user_prompt=ctx.user_prompt,
        prompt_assistant_prefix=ctx.prompt_assistant_prefix,
        prompt_assistant_suffix=ctx.prompt_assistant_suffix,
    )
    with tqdm(
        total=len(dataset),
        desc=f"  {'tokenizing':<16}",
        unit="examples",
        bar_format="{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
        ncols=1000,
    ) as pbar:

        def tokenize(examples):
            """
            Tokenize one dataset batch and advance the progress bar.

            Calls _tokenize_batch on the ctx-like view with the precomputed lengths, then
            updates pbar by the number of tokenized examples and returns the result.
            """
            out = _tokenize_batch(view, examples, max_seq_len, prompt_len)
            pbar.update(len(out["input_ids"]))
            return out

        disable_progress_bars()
        try:
            tokenized = dataset.map(
                tokenize, batched=True, remove_columns=dataset.column_names
            )
        finally:
            enable_progress_bars()
    tokenized = tokenized.with_format("torch")
    max_physical = ctx.config["training"]["max_physical_batch_size"]
    logical_batch = ctx.derived["batch_size"]
    is_dp = ctx.config["dp"]["epsilon"] is not None
    if is_dp:
        ctx.accumulation_steps = 1
        ctx.dataloader = DataLoader(tokenized, batch_size=logical_batch, shuffle=True)
    else:
        ctx.accumulation_steps = math.ceil(logical_batch / max_physical)
        ctx.dataloader = DataLoader(
            tokenized, batch_size=max_physical, shuffle=True, drop_last=True
        )
    ctx.optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, ctx.model.parameters()),
        lr=ctx.derived["learning_rate"],
        weight_decay=ctx.config["training"]["weight_decay"],
    )
    ctx.model.config.use_cache = False
    dp_sigma = None
    if ctx.config["dp"]["epsilon"] is not None:
        from opacus import PrivacyEngine

        ctx.derived["sample_rate"] = round(1 / len(ctx.dataloader), 7)
        privacy_engine = ctx.privacy_engine
        if privacy_engine is None:
            privacy_engine = PrivacyEngine(accountant="rdp")
        private_kwargs = {
            "module": ctx.model,
            "optimizer": ctx.optimizer,
            "data_loader": ctx.dataloader,
            "max_grad_norm": ctx.config["training"]["max_grad_norm"],
            "grad_sample_mode": "hooks",
            "poisson_sampling": True,
        }
        if noise_multiplier is None:
            private = privacy_engine.make_private_with_epsilon(
                epochs=ctx.config["training"]["epochs"],
                target_epsilon=ctx.config["dp"]["epsilon"],
                target_delta=ctx.derived["delta"],
                alphas=RDP_ALPHAS,
                **private_kwargs,
            )
        else:
            private = privacy_engine.make_private(
                noise_multiplier=noise_multiplier, **private_kwargs
            )
        ctx.model, ctx.optimizer, ctx.dataloader = private
        ctx.dataloader.collate_fn.first_batch = {
            k: v[:0] for k, v in tokenized[:1].items()
        }
        ctx.privacy_engine = privacy_engine
        dp_sigma = ctx.optimizer.noise_multiplier
    ctx.derived["sigma"] = dp_sigma
    ctx.derived["max_seq_len"] = max_seq_len
