# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0


def run(ctx):
    """
    Run the save-results step for the current pair.

    Logs the saved SVG plots by calling _log_plots; no file is written here.
    """
    print("===========================| SaveResults started...\n")

    _log_plots(ctx)

    print("\n===========================| SaveResults completed.")


def _log_plots(ctx):
    """
    Log the model, the dataset, and the SVG plots saved in the pair's plots directory.

    Globs ctx.plots_dir for *.svg files and prints each file name in sorted order.
    """
    print(f"  {'model':<16}: {ctx.model}")
    print(f"  {'dataset':<16}: {ctx.dataset}")
    plots = list(ctx.plots_dir.glob("*.svg"))
    for plot in sorted(plots):
        print(f"  {'saved':<16}: {plot.name}")
