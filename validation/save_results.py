# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json

from gui.results import fmt, summarize


def run(ctx):
    """
    Run the save-results stage on the validation context.

    Prints banners, writes the metrics into the synthetic file and prints the summary.
    """
    print("===========================| SaveResults started...\n")

    raw = _save_validation_results(ctx)

    print(f"  {'saved':<16}: {ctx.synthetic_file.name}")
    _print_summary(raw)

    print("\n===========================| SaveResults completed.")


def _save_validation_results(ctx):
    """
    Write the computed metrics into the synthetic JSON file and return its content.

    Re-reads the file, sets its "metrics" key to ctx.metrics and overwrites it as indented JSON.
    """
    raw = json.loads(ctx.synthetic_file.read_text(encoding="utf-8"))
    raw["metrics"] = ctx.metrics

    ctx.synthetic_file.write_text(
        json.dumps(raw, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return raw


def _print_summary(raw):
    """
    Print the ratings and details summary of the saved results.

    Uses gui.results.summarize to get two (title, value) lists, then prints each as an aligned,
    fmt-formatted line, with a blank line before and between the two lists.
    """
    ratings, details = summarize(raw)
    width = max(len(title) for title, _ in ratings + details)
    print()
    for title, value in ratings:
        print(f"  {title:<{width}}: {fmt(value)}")
    print()
    for title, value in details:
        print(f"  {title:<{width}}: {fmt(value)}")
