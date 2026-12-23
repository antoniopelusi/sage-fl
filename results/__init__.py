# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from .aggregate_fidelity import run as aggregate_fidelity
from .aggregate_load_data import run as aggregate_load_data
from .aggregate_privacy import run as aggregate_privacy
from .aggregate_save_results import run as aggregate_save_results
from .aggregate_setup import run as aggregate_setup
from .aggregate_utility import run as aggregate_utility
from .pair_fidelity import run as pair_fidelity
from .pair_load_data import run as pair_load_data
from .pair_privacy import run as pair_privacy
from .pair_save_results import run as pair_save_results
from .pair_setup import run as pair_setup
from .pair_utility import run as pair_utility
from .pdf_build import run as pdf_build
from .pdf_setup import run as pdf_setup


class PairResults:
    """
    Coordinate the per-pair evaluation results pipeline.

    Defines the pipeline step methods executed sequentially for each model and dataset pair.
    """

    def __init__(self):
        """
        Initialize the per-pair results context.

        Prints the header banner and sets the path, pair, run, and metrics attributes to empty
        defaults, to be populated by the pipeline steps.
        """
        print("===========================|")
        print(" (\\ SAGE                   |")
        print(" (c) 2026 Antonio Pelusi   |")
        print(" Apache-2.0                |")
        print("---------------------------|")
        print(" RESULTS (PAIR)            |")
        print("===========================|")

        self.synthetics_dir = None
        self.pairs = []
        self.runs_by_pair = {}

        self.model = None
        self.dataset = None
        self.plots_dir = None
        self.runs = []
        self.metrics_df = None
        self.trtr_row = None

    setup = pair_setup
    load_data = pair_load_data
    fidelity = pair_fidelity
    utility = pair_utility
    privacy = pair_privacy
    save_results = pair_save_results


class AggregateResults:
    """
    Coordinate the aggregate evaluation results pipeline across all pairs.

    Defines the pipeline step methods executed to summarize metrics and plots across models and
    datasets.
    """

    def __init__(self):
        """
        Initialize the aggregate results context.

        Prints the header banner and sets up empty paths, record lists, and metrics storage.
        """
        print("===========================|")
        print(" (\\ SAGE                   |")
        print(" (c) 2026 Antonio Pelusi   |")
        print(" Apache-2.0                |")
        print("---------------------------|")
        print(" RESULTS (AGGREGATE)       |")
        print("===========================|")

        self.synthetics_dir = None
        self.plots_dir = None
        self.output_file = None
        self.rows = []
        self.skipped = []
        self.metrics_df = None

    setup = aggregate_setup
    load_data = aggregate_load_data
    fidelity = aggregate_fidelity
    utility = aggregate_utility
    privacy = aggregate_privacy
    save_results = aggregate_save_results


class PDFResults:
    """
    Coordinate the PDF report generation pipeline.

    Defines the setup and build steps for compiling exported metric plots into a document.
    """

    def __init__(self):
        """
        Initialize the PDF report generation context.

        Prints the header banner and sets the results directory and output file attributes to
        None.
        """
        print("===========================|")
        print(" (\\ SAGE                   |")
        print(" (c) 2026 Antonio Pelusi   |")
        print(" Apache-2.0                |")
        print("---------------------------|")
        print(" RESULTS (PDF)             |")
        print("===========================|")

        self.results_dir = None
        self.output_file = None

    setup = pdf_setup
    build = pdf_build
