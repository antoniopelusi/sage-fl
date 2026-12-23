# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0


def render(ctx, messages, **kwargs):
    """
    Render chat messages into prompt text with the model's chat template.

    Calls the tokenizer's `apply_chat_template` without tokenizing, passing the configured
    `thinking` flag; if the template rejects that argument (TypeError), retries without it.
    """
    try:
        return ctx.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            enable_thinking=ctx.config["generation"]["thinking"],
            **kwargs,
        )
    except TypeError:
        return ctx.tokenizer.apply_chat_template(messages, tokenize=False, **kwargs)
