# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import os
import time

_STARTED = time.perf_counter()

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from pathlib import Path

from .build_prompt import run as build_prompt
from .generate import run as generate
from .load_data import run as load_data
from .load_model import run as load_model
from .setup import run as setup
from .setup_finetuning import run as setup_finetuning
from .train import run as train


class Generation:
    """
    Hold the shared state and stages of the SAGE generation pipeline.

    Instances act as the `ctx` object passed to each stage; the stage functions are bound as methods.
    """

    def __init__(self, config_file=None):
        """
        Initialize the generation context from a config file path.

        Raises if no path is given, prints the banner, then creates empty config, path, prompt,
        model and training state that the pipeline stages (`setup`, `load_model`, ...) fill later.
        """
        if not config_file:
            raise ValueError("Usage: Generation(<CONFIG_FILE>)")
        print("===========================|")
        print(" (\\ SAGE                   |")
        print(" (c) 2026 Antonio Pelusi   |")
        print(" Apache-2.0                |")
        print("---------------------------|")
        print(" GENERATION                |")
        print("===========================|")
        self.config_file = config_file
        self.started = _STARTED

        self.config = {}
        self.run_name = ""
        self.adapters_dir = Path()
        self.train_file = Path()
        self.split_file = Path()
        self.test_file = None
        self.synthetic_file = Path()
        self.synthetic_csv_file = Path()
        self.required_fields = {}
        self.nullable_fields = set()

        self.prompt_system = ""
        self.prompt_user = ""
        self.prompt_constraints = []
        self.prompt_assistant_prefix = ""
        self.prompt_assistant_suffix = ""

        self.model = None
        self.tokenizer = None
        self.train_records = []
        self.previous_records = []
        self.test_records = []
        self.field_stats = {}
        self.user_prompt = ""
        self.gen_user_prompt = ""
        self.prompt_text = ""

        self.num_samples = None
        self.accumulation_steps = None

        self.derived = {
            "batch_size": None,
            "sample_rate": None,
            "learning_rate": None,
            "max_seq_len": None,
            "delta": None,
            "sigma": None,
            "epsilon_achieved": None,
        }

        self.skip_training = False
        self.optimizer = None
        self.dataloader = None
        self.privacy_engine = None
        self.fl_shards = None
        self.fl_sigmas = None
        self.fl_engines = None

    setup = setup
    load_model = load_model
    load_data = load_data
    build_prompt = build_prompt
    setup_finetuning = setup_finetuning
    train = train
    generate = generate
