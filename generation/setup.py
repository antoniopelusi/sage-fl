# Copyright 2026 Antonio Pelusi
# SPDX-License-Identifier: Apache-2.0

import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from . import device

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

_SCHEMA_KEYS = {
    "config": ("model", "dataset", "prompt", "training", "dp", "generation"),
    "model": ("name", "source"),
    "dataset": (
        "name",
        "source",
        "train_split",
        "train_fraction",
        "test_split",
        "test_fraction",
        "fields",
    ),
    "field": ("type", "range", "nullable", "is_target"),
    "prompt": (
        "max_categories_to_list",
        "seq_len_safety_margin",
        "system",
        "user",
        "constraints",
        "assistant_prefix",
        "assistant_suffix",
    ),
    "training": (
        "epochs",
        "fl",
        "sample_rate_target",
        "max_physical_batch_size",
        "lr_base",
        "lr_ref_batch_size",
        "weight_decay",
        "max_grad_norm",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
    ),
    "dp": ("epsilon", "delta_denominator_factor"),
    "generation": (
        "seed",
        "num_samples",
        "inference_batch_size",
        "max_new_tokens",
        "temperature",
        "top_p",
        "repetition_penalty",
        "filter_original_duplicates",
        "filter_synthetic_duplicates",
        "thinking",
        "extra_constraints",
        "few_shot",
        "autofill",
        "autocompletion",
    ),
}


def run(ctx):
    """
    Run the setup stage: select the GPU, load the config and prepare the context.

    Selects the GPU, loads and validates the config, fills ctx, creates the output
    directories, then prints a summary of the main settings (model, dataset, epochs, fl,
    few_shot, epsilon, num_samples, seed) and the device and GPU stats.
    """
    print("===========================| Setup started...\n")

    _select_gpu()
    config = _load_and_validate_config(ctx)
    _init_ctx(ctx, config)
    _prepare_directories(ctx)
    epochs = config["training"]["epochs"]
    fl = config["training"]["fl"]
    epsilon = config["dp"]["epsilon"]
    print(f"  {'model':<16}: {config['model']['name'].split('/')[-1]}")
    print(f"  {'dataset':<16}: {config['dataset']['name'].split('/')[-1]}")
    if epochs == 0:
        print(f"  {'epochs':<16}: {'icl':<18} (epochs=0)")
    else:
        print(f"  {'epochs':<16}: {epochs}")
    if fl is None:
        print(f"  {'fl':<16}: {'disabled':<18} (fl=null)")
    else:
        print(f"  {'fl':<16}: {fl}")
    few_shot = config["generation"]["few_shot"]
    if few_shot is None:
        print(f"  {'few_shot':<16}: {'disabled':<18} (few_shot=null)")
    else:
        print(f"  {'few_shot':<16}: {few_shot}")
    if epsilon is None:
        print(f"  {'epsilon':<16}: {'disabled':<18} (epsilon=null)")
    else:
        print(f"  {'epsilon':<16}: {epsilon}")
    print(f"  {'num_samples':<16}: {config['generation']['num_samples']}")
    print(f"  {'seed':<16}: {config['generation']['seed']}")
    print(f"  {'device':<16}: {device.name()}")
    for label, value in device.gpu_stats():
        print(f"  {label:<16}: {value}")

    print("\n===========================| Setup completed.")


def _select_gpu():
    """
    Select the GPU with the most free memory via CUDA_VISIBLE_DEVICES.

    Returns at once when CUDA_VISIBLE_DEVICES is already set to a non-empty value. Otherwise it
    queries nvidia-smi, returns silently if it is missing, fails or prints nothing, and sets the
    variable to the index of the GPU with the largest free memory.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total,memory.free,temperature.gpu,utilization.gpu",
                "--format=csv,nounits,noheader",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return
    if result.returncode != 0 or not result.stdout.strip():
        return
    rows = [r.strip().split(", ") for r in result.stdout.strip().split("\n")]
    free = [int(r[4]) for r in rows]
    best = free.index(max(free))
    idx = rows[best][0]
    os.environ["CUDA_VISIBLE_DEVICES"] = idx


def _load_and_validate_config(ctx):
    """
    Load the configuration file from ctx, validate it and seed all RNGs.

    Runs _load_config on ctx.config_file, then _validate_config, then _set_all_seeds with
    generation.seed, and returns the config dict.
    """
    config = _load_config(ctx.config_file)
    _validate_config(config)
    _set_all_seeds(config["generation"]["seed"])
    return config


def _load_config(config_file):
    """
    Read a JSON configuration file and return it as a dict.

    A relative file name is resolved against the project's configs directory, while an
    absolute path is used as is. The file is read as UTF-8 and parsed with json.loads.
    """
    config_path = Path(config_file)
    if not config_path.is_absolute():
        config_path = _PROJECT_ROOT / "configs" / config_file
    return json.loads(config_path.read_text(encoding="utf-8"))


def _init_ctx(ctx, config):
    """
    Populate the shared ctx with settings derived from the validated config.

    Sets ctx.config, run_name (config file stem), adapters_dir, the train, split, test (None when
    test_fraction is 0) and synthetic JSON/CSV file paths under data/, required_fields,
    nullable_fields (a set) and the prompt_* attributes.
    """
    ds_base = config["dataset"]["name"].split("/")[-1]
    stem = Path(ctx.config_file).stem
    dataset_dir = _PROJECT_ROOT / "data" / "datasets" / stem
    synthetics_dir = _PROJECT_ROOT / "data" / "synthetics"
    type_map = {"int": int, "str": str, "float": float}
    ctx.config = config
    ctx.run_name = stem
    ctx.adapters_dir = _PROJECT_ROOT / "data" / "adapters"
    ctx.train_file = dataset_dir / f"{ds_base}_train.csv"
    ctx.split_file = dataset_dir / f"{ds_base}.json"
    ctx.test_file = (
        (dataset_dir / f"{ds_base}_test.csv")
        if config["dataset"]["test_fraction"] > 0
        else None
    )
    ctx.synthetic_file = synthetics_dir / f"{stem}_synthetic.json"
    ctx.synthetic_csv_file = synthetics_dir / f"{stem}_synthetic.csv"
    ctx.required_fields = {
        k: type_map[v["type"]] for k, v in config["dataset"]["fields"].items()
    }
    ctx.nullable_fields = {
        k for k, v in config["dataset"]["fields"].items() if v["nullable"]
    }
    ctx.prompt_system = "\n".join(config["prompt"]["system"])
    ctx.prompt_user = config["prompt"]["user"]
    ctx.prompt_constraints = config["prompt"]["constraints"]
    ctx.prompt_assistant_prefix = config["prompt"]["assistant_prefix"]
    ctx.prompt_assistant_suffix = config["prompt"]["assistant_suffix"]


def _prepare_directories(ctx):
    """
    Create the output directories needed by the run.

    Calls mkdir (parents, exist_ok) on the parent of the train file, the adapters directory
    and the parents of the synthetic JSON and CSV files, all taken from ctx.
    """
    ctx.train_file.parent.mkdir(parents=True, exist_ok=True)
    ctx.adapters_dir.mkdir(parents=True, exist_ok=True)
    ctx.synthetic_file.parent.mkdir(parents=True, exist_ok=True)
    ctx.synthetic_csv_file.parent.mkdir(parents=True, exist_ok=True)


def _set_all_seeds(seed):
    """
    Seed every random number generator for reproducible runs.

    Sets PYTHONHASHSEED, then seeds random, numpy and torch (CPU and all CUDA devices), and
    forces deterministic cuDNN with benchmark mode disabled.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _check_keys(obj, kind, path):
    """
    Check that a config object is a dict with exactly the expected schema keys.

    Looks up the expected keys for the given kind in _SCHEMA_KEYS and raises TypeError if obj
    is not a dict, or ValueError listing missing and unexpected keys, prefixed with path.
    """
    if not isinstance(obj, dict):
        raise TypeError(f"{path} must be a dict")
    expected = _SCHEMA_KEYS[kind]
    missing = [k for k in expected if k not in obj]
    unexpected = [k for k in obj if k not in expected]
    if missing or unexpected:
        raise ValueError(
            f"{path}: missing keys {missing}, unexpected keys {unexpected}"
        )


def _validate_config(config):
    """
    Validate the whole configuration dict, raising on the first error found.

    Checks the schema keys of the config and each section, then the type and value ranges of
    the model, dataset (including each field), prompt, training, dp and generation settings,
    and finally delegates to the autofill, autocompletion and dp validators.
    """
    _check_keys(config, "config", "config")
    for section in _SCHEMA_KEYS["config"]:
        _check_keys(config[section], section, f"config.{section}")
    model = config["model"]
    if not isinstance(model.get("name"), str):
        raise TypeError("config.model.name must be a string")
    if model.get("source") not in ("hf", "local"):
        raise ValueError("config.model.source must be 'hf' or 'local'")
    ds = config["dataset"]
    if not isinstance(ds.get("name"), str):
        raise TypeError("config.dataset.name must be a string")
    if ds.get("source") not in ("hf", "local"):
        raise ValueError("config.dataset.source must be 'hf' or 'local'")
    if not isinstance(ds.get("train_split"), str):
        raise TypeError("config.dataset.train_split must be a string")
    if not isinstance(ds.get("train_fraction"), (int, float)) or not (
        0 < ds["train_fraction"] <= 1
    ):
        raise ValueError("config.dataset.train_fraction must be a number in (0, 1]")
    test_split = ds["test_split"]
    if test_split is not None and not isinstance(test_split, str):
        raise TypeError("config.dataset.test_split must be a string or null")
    test_frac = ds["test_fraction"]
    if not isinstance(test_frac, (int, float)) or not (0 <= test_frac <= 1):
        raise ValueError("config.dataset.test_fraction must be a number in [0, 1]")
    if test_split is None and ds["train_fraction"] + test_frac > 1.0:
        raise ValueError(
            f"train_fraction + test_fraction = {ds['train_fraction'] + test_frac} must be <= 1 when test_split is null"
        )
    fields = ds.get("fields")
    if not isinstance(fields, dict):
        raise TypeError("config.dataset.fields must be a dict")
    target_count = 0
    for fname, fcfg in fields.items():
        if not isinstance(fname, str):
            raise TypeError("fields keys must be strings")
        _check_keys(fcfg, "field", f"config.dataset.fields['{fname}']")
        type_str = fcfg.get("type")
        if type_str not in ("str", "int", "float"):
            raise ValueError(f"fields['{fname}'].type must be 'str', 'int', or 'float'")
        range_val = fcfg["range"]
        if type_str == "str":
            if range_val is not None and not (
                isinstance(range_val, list)
                and all(isinstance(c, str) for c in range_val)
                and len(set(range_val)) == len(range_val)
            ):
                raise ValueError(
                    f"fields['{fname}'].range must be a list of distinct categories ([] = infer from training data) or null (free text) for str fields"
                )
        else:
            if range_val is not None:
                if not isinstance(range_val, list) or (
                    len(range_val) != 0 and len(range_val) != 2
                ):
                    raise ValueError(
                        f"fields['{fname}'].range must be [], [min, max], or null"
                    )
                if len(range_val) == 2:
                    lo, hi = range_val
                    if (
                        not isinstance(lo, (int, float))
                        or not isinstance(hi, (int, float))
                        or lo > hi
                    ):
                        raise ValueError(
                            f"fields['{fname}'].range [min, max] must have numeric min <= max"
                        )
        if not isinstance(fcfg.get("nullable"), bool):
            raise TypeError(f"fields['{fname}'].nullable must be a boolean")
        if not isinstance(fcfg.get("is_target"), bool):
            raise TypeError(f"fields['{fname}'].is_target must be a boolean")
        if fcfg["is_target"]:
            target_count += 1
    if target_count > 1:
        raise ValueError(
            "config.dataset.fields: at most one field can have is_target=true"
        )
    prompt = config["prompt"]
    if (
        not isinstance(prompt.get("max_categories_to_list"), int)
        or prompt["max_categories_to_list"] <= 0
    ):
        raise ValueError("config.prompt.max_categories_to_list must be a positive int")
    if (
        not isinstance(prompt.get("seq_len_safety_margin"), int)
        or prompt["seq_len_safety_margin"] < 0
    ):
        raise ValueError(
            "config.prompt.seq_len_safety_margin must be a non-negative int"
        )
    system = prompt.get("system")
    if (
        not isinstance(system, list)
        or not system
        or not all(isinstance(line, str) and line.strip() for line in system)
    ):
        raise ValueError(
            "config.prompt.system must be a non-empty list of non-empty strings"
        )
    if not isinstance(prompt.get("user"), str) or not prompt["user"].strip():
        raise ValueError("config.prompt.user must be a non-empty string")
    constraints = prompt.get("constraints")
    if (
        not isinstance(constraints, list)
        or not constraints
        or not all(isinstance(c, str) and c.strip() for c in constraints)
    ):
        raise ValueError(
            "config.prompt.constraints must be a non-empty list of non-empty strings"
        )
    if not isinstance(prompt.get("assistant_prefix"), str):
        raise TypeError("config.prompt.assistant_prefix must be a string")
    if not isinstance(prompt.get("assistant_suffix"), str):
        raise TypeError("config.prompt.assistant_suffix must be a string")
    training = config["training"]
    if not isinstance(training.get("epochs"), int) or training["epochs"] < 0:
        raise ValueError("config.training.epochs must be a non-negative int")
    fl = training["fl"]
    if fl is not None and (not isinstance(fl, int) or isinstance(fl, bool) or fl < 2):
        raise ValueError("config.training.fl must be null or an int >= 2")
    if fl is not None and training["epochs"] == 0:
        raise ValueError("config.training.fl requires config.training.epochs >= 1")
    if not isinstance(training.get("sample_rate_target"), (int, float)) or not (
        0 < training["sample_rate_target"] < 1
    ):
        raise ValueError(
            "config.training.sample_rate_target must be a number in (0, 1)"
        )
    if (
        not isinstance(training.get("max_physical_batch_size"), int)
        or training["max_physical_batch_size"] <= 0
    ):
        raise ValueError(
            "config.training.max_physical_batch_size must be a positive int"
        )
    if (
        not isinstance(training.get("lr_base"), (int, float))
        or training["lr_base"] <= 0
    ):
        raise ValueError("config.training.lr_base must be a positive number")
    if (
        not isinstance(training.get("lr_ref_batch_size"), int)
        or training["lr_ref_batch_size"] <= 0
    ):
        raise ValueError("config.training.lr_ref_batch_size must be a positive int")
    if (
        not isinstance(training.get("weight_decay"), (int, float))
        or training["weight_decay"] < 0
    ):
        raise ValueError("config.training.weight_decay must be a non-negative number")
    if (
        not isinstance(training.get("max_grad_norm"), (int, float))
        or training["max_grad_norm"] <= 0
    ):
        raise ValueError("config.training.max_grad_norm must be a positive number")
    if not isinstance(training.get("lora_r"), int) or training["lora_r"] <= 0:
        raise ValueError("config.training.lora_r must be a positive int")
    if (
        not isinstance(training.get("lora_alpha"), (int, float))
        or training["lora_alpha"] <= 0
    ):
        raise ValueError("config.training.lora_alpha must be a positive number")
    if not isinstance(training.get("lora_dropout"), (int, float)) or not (
        0 <= training["lora_dropout"] < 1
    ):
        raise ValueError("config.training.lora_dropout must be a number in [0, 1)")
    if (
        not isinstance(training.get("target_modules"), list)
        or not training["target_modules"]
    ):
        raise ValueError("config.training.target_modules must be a non-empty list")
    dp = config["dp"]
    if dp["epsilon"] is not None and (
        not isinstance(dp["epsilon"], (int, float)) or dp["epsilon"] <= 0
    ):
        raise ValueError("config.dp.epsilon must be a positive number or null")
    if (
        not isinstance(dp.get("delta_denominator_factor"), (int, float))
        or dp["delta_denominator_factor"] <= 0
    ):
        raise ValueError("config.dp.delta_denominator_factor must be a positive number")
    gen = config["generation"]
    if not isinstance(gen.get("seed"), int):
        raise TypeError("config.generation.seed must be an int")
    num_samples = gen.get("num_samples")
    if num_samples not in ("train", "test") and (
        not isinstance(num_samples, int)
        or isinstance(num_samples, bool)
        or num_samples <= 0
    ):
        raise ValueError(
            "config.generation.num_samples must be a positive int, 'train' or 'test'"
        )
    if num_samples == "test" and not config["dataset"]["test_fraction"] > 0:
        raise ValueError(
            "config.generation.num_samples 'test' requires dataset.test_fraction > 0"
        )
    if (
        not isinstance(gen.get("inference_batch_size"), int)
        or gen["inference_batch_size"] <= 0
    ):
        raise ValueError(
            "config.generation.inference_batch_size must be a positive int"
        )
    if not isinstance(gen.get("max_new_tokens"), int) or gen["max_new_tokens"] <= 0:
        raise ValueError("config.generation.max_new_tokens must be a positive int")
    if not isinstance(gen.get("temperature"), (int, float)) or gen["temperature"] <= 0:
        raise ValueError("config.generation.temperature must be a positive number")
    if not isinstance(gen.get("top_p"), (int, float)) or not (0 < gen["top_p"] <= 1):
        raise ValueError("config.generation.top_p must be a number in (0, 1]")
    if (
        not isinstance(gen.get("repetition_penalty"), (int, float))
        or gen["repetition_penalty"] <= 0
    ):
        raise ValueError(
            "config.generation.repetition_penalty must be a positive number"
        )
    for flag in ("filter_original_duplicates", "filter_synthetic_duplicates"):
        if not isinstance(gen.get(flag), bool):
            raise TypeError(f"config.generation.{flag} must be a boolean")
    if not isinstance(gen["thinking"], bool):
        raise TypeError("config.generation.thinking must be a boolean")
    extra_constraints = gen["extra_constraints"]
    if extra_constraints is not None and (
        not isinstance(extra_constraints, list)
        or not all(isinstance(c, str) and c.strip() for c in extra_constraints)
    ):
        raise ValueError(
            "config.generation.extra_constraints must be a list of non-empty strings"
        )
    few_shot = gen["few_shot"]
    if few_shot is not None and (
        not isinstance(few_shot, int) or isinstance(few_shot, bool) or few_shot < 1
    ):
        raise ValueError("config.generation.few_shot must be a positive int or null")
    if few_shot is not None and config["training"]["epochs"] != 0:
        raise ValueError(
            "config.generation.few_shot requires config.training.epochs == 0"
        )
    _validate_autofill(config)
    _validate_autocompletion(config)
    _validate_dp(config)


def _validate_dp(config):
    """
    Reject config options that are incompatible with differential privacy.

    Does nothing when dp.epsilon is null. Otherwise it raises ValueError if any field range is
    [], filter_original_duplicates is set, autofill uses [], or few_shot is not null.
    """
    if config["dp"]["epsilon"] is None:
        return
    if any(f["range"] == [] for f in config["dataset"]["fields"].values()):
        raise ValueError(
            "config.dataset.fields: range [] infers values from the training data and is not allowed with dp.epsilon"
        )
    if config["generation"]["filter_original_duplicates"]:
        raise ValueError(
            "config.generation.filter_original_duplicates is not allowed with dp.epsilon"
        )
    if any(v == [] for v in (config["generation"]["autofill"] or {}).values()):
        raise ValueError(
            "config.generation.autofill: [] draws from training data and is not allowed with dp.epsilon"
        )
    if config["generation"]["few_shot"] is not None:
        raise ValueError(
            "config.generation.few_shot copies training records into the prompt and is not allowed with dp.epsilon"
        )


def _validate_autofill(config):
    """
    Validate the optional generation.autofill setting.

    Returns early when it is null. Otherwise it requires a non-empty dict whose keys are the
    first dataset fields in order (leaving one to generate), and checks each value (or list
    item) against the field type and, for numeric lists, that it is [] or [min, max] with
    min <= max.
    """
    autofill = config["generation"]["autofill"]
    if autofill is None:
        return
    if not isinstance(autofill, dict) or not autofill:
        raise ValueError("config.generation.autofill must be a non-empty dict or null")
    fields = config["dataset"]["fields"]
    names = list(autofill)
    if len(names) >= len(fields) or names != list(fields)[: len(names)]:
        raise ValueError(
            "config.generation.autofill keys must be the first dataset fields, "
            "in order, leaving at least one field to generate"
        )
    py_types = {"int": int, "float": (int, float), "str": str}
    for fname, value in autofill.items():
        ftype = fields[fname]["type"]
        values = value if isinstance(value, list) else [value]
        if not all(
            isinstance(v, py_types[ftype]) and not isinstance(v, bool) for v in values
        ):
            raise TypeError(
                f"config.generation.autofill['{fname}'] must be of type '{ftype}'"
            )
        if (
            isinstance(value, list)
            and ftype != "str"
            and (len(value) not in (0, 2) or (value and value[0] > value[1]))
        ):
            raise ValueError(
                f"config.generation.autofill['{fname}'] must be a value, [], or [min, max] with min <= max"
            )


def _validate_autocompletion(config):
    """
    Validate the optional generation.autocompletion setting.

    Returns early when it is null. Otherwise it rejects use together with autofill, requires a
    single 'train'/'test' key matching num_samples, and requires the listed fields to be the
    last dataset fields in order, leaving at least one field in the prefix.
    """
    autocompletion = config["generation"]["autocompletion"]
    if autocompletion is None:
        return
    if config["generation"]["autofill"] is not None:
        raise ValueError(
            "config.generation.autofill and config.generation.autocompletion are mutually exclusive"
        )
    if not isinstance(autocompletion, dict) or len(autocompletion) != 1:
        raise ValueError(
            "config.generation.autocompletion must be null or a dict with a single key, 'train' or 'test'"
        )
    ((source, names),) = autocompletion.items()
    if source not in ("train", "test"):
        raise ValueError(
            "config.generation.autocompletion key must be 'train' or 'test'"
        )
    if config["generation"]["num_samples"] != source:
        raise ValueError(
            f"config.generation.autocompletion '{source}' requires num_samples '{source}'"
        )
    fields = list(config["dataset"]["fields"])
    if (
        not isinstance(names, list)
        or not names
        or len(names) >= len(fields)
        or names != fields[-len(names) :]
    ):
        raise ValueError(
            "config.generation.autocompletion fields must be the last dataset fields, "
            "in order, leaving at least one field in the prefix"
        )
