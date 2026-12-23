# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from .fidelity import run as fidelity
from .load_data import run as load_data
from .privacy import run as privacy
from .save_results import run as save_results
from .setup import run as setup
from .utility import run as utility


class Validation:
    """
    Hold the state and pipeline steps for validating a synthetic dataset.

    The steps (setup, load_data, fidelity, utility, privacy, save_results) are bound
    as methods from the sibling modules and share this object as their context.
    """

    def __init__(self, config_file=None):
        """
        Initialize the validation context with a banner and empty state.

        Raises ValueError if no config file is given; otherwise stores it, sets file paths,
        target and dataframes to None, column lists to empty, and builds the metrics skeleton
        with every value None (or an empty list).
        """
        if not config_file:
            raise ValueError("Usage: Validation(<CONFIG_FILE>)")
        print("===========================|")
        print(" (\\ SAGE                   |")
        print(" (c) 2026 Antonio Pelusi   |")
        print(" Apache-2.0                |")
        print("---------------------------|")
        print(" VALIDATION                |")
        print("===========================|")
        self.config_file = config_file

        self.synthetic_file = None
        self.target_field = None
        self.target_type = None

        self.train_file = None
        self.test_file = None

        self.train_df = None
        self.synt_df = None
        self.test_df = None
        self.num_cols = []
        self.cat_cols = []
        self.str_cols = []

        self.metrics = {
            "fidelity": {
                "tvd": {
                    "numerical": None,
                    "categorical": None,
                    "total": None,
                },
                "correlation": {
                    "max_error": None,
                    "total_error": None,
                    "worst_pair": None,
                },
            },
            "utility": {
                "metric_name": None,
                "tstr_tree": {"mean": None, "std": None},
                "tstr_lr": {"mean": None, "std": None},
                "tstr_rf": {"mean": None, "std": None},
                "tstr_mlp": {"mean": None, "std": None},
                "trtr_tree": {"mean": None, "std": None},
                "trtr_lr": {"mean": None, "std": None},
                "trtr_rf": {"mean": None, "std": None},
                "trtr_mlp": {"mean": None, "std": None},
            },
            "privacy": {
                "dcr_mean_synt_to_train": None,
                "dcr_train_mean": None,
                "dcr_ratio": None,
                "qi_count_train": None,
                "qi_count_synt": None,
                "dup_orig_count": None,
                "dup_synt_count": None,
                "qi_train": [],
                "qi_synt": [],
                "direct_excluded": [],
                "dcr_mia": {
                    "auc": None,
                    "accuracy": None,
                    "tpr_at_fpr_01": None,
                    "tpr_at_fpr_1": None,
                },
                "dcr_mia_num": {
                    "auc": None,
                    "accuracy": None,
                    "tpr_at_fpr_01": None,
                    "tpr_at_fpr_1": None,
                },
                "dcr_mia_cat": {
                    "auc": None,
                    "accuracy": None,
                    "tpr_at_fpr_01": None,
                    "tpr_at_fpr_1": None,
                },
            },
        }

    setup = setup
    load_data = load_data
    fidelity = fidelity
    utility = utility
    privacy = privacy
    save_results = save_results
