<div align="center">
<table>
  <tr>
    <td align="center" valign="middle">
      <h3>
          <img src="logo.svg" height="20" align="absmiddle"> SAGE
      </h3>
      <sub><code><b>S</b>chema-<b>A</b>ware <b>G</b>eneration <b>E</b>ngine</code></sub>
      <br><br>
    </td>
  </tr>
</table>

<br>

<b>Differentially private synthetic tabular data, generated and evaluated end to end.</b>

<code>fine-tune</code> → <code>generate</code> → <code>evaluate</code>

<a href="https://antoniopelusi.github.io/sage"><b>Live simulation</b></a>

SAGE fine-tunes an instruction-tuned LLM with LoRA on a real tabular dataset,<br>
optionally under differential privacy with the Opacus RDP accountant and a configurable privacy budget ε.<br>
The model then generates new records as JSON, and the synthetic output is evaluated for fidelity, utility and privacy.<br>

<br>

</div>

## Contents

1. [Setup](#setup)
2. [Usage](#usage)
3. [Generation](#generation)
4. [Validation](#validation)
5. [Results](#results)
6. [GUI](#gui)
7. [Project structure](#project-structure)

---

## Setup

```bash
make setup
```

> Requires [`uv`](https://docs.astral.sh/uv/getting-started/installation/), which installs Python 3.13.15 in `.venv`. Generation runs on NVIDIA (CUDA), AMD (ROCm, with the ROCm build of `torch`), Apple Silicon (MPS) or CPU, picked automatically in this order. CPU is only practical for very small models.
>
> Tested on Linux and macOS.

Libraries used by each stage (all listed in [`requirements.in`](requirements.in)):

1. **Generation**
   - `datasets`: loads the real dataset from the Hugging Face Hub and tokenizes the training set.
   - `pandas`: handles the tabular data (loading, subsampling, schema validation).
   - `numpy`: seeds the random number generators.
   - `torch`: model training and text generation.
   - `transformers`: loads the base model and its tokenizer.
   - `peft`: LoRA adapters for fine-tuning.
   - `opacus`: DP training (RDP accountant, per-sample clipping, Poisson sampling); used only when `dp.epsilon` is set.
   - `tqdm`: progress bars for tokenizing, training and generation.
2. **Validation**
   - `pandas`: handles the train, test and synthetic data.
   - `numpy`: fidelity (TVD, correlation) and privacy computations.
   - `scikit-learn`: TSTR models and preprocessing (utility), encoders, scalers, nearest-neighbor search and ROC metrics (DCR, MIA).
   - `readi-privacy`: quasi-identifier detection and k-anonymity check (`qi_count`).
3. **Results**
   - `pandas`: aggregates the metrics of all runs.
   - `matplotlib`: draws the SVG plots.
   - `seaborn`: plot theme and color palettes.
   - `reportlab`: builds the PDF report.
   - `svglib`: converts the SVG plots to embed them in the PDF.
4. **GUI**
   - `nicegui`: web interface to load configs, run the pipeline and follow its progress.

`ruff` is not used by any stage: it is only a development tool for `make format`.

### Tested models

- [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
- [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) **(best)**
- [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B)
- [`ibm-granite/granite-3.3-2b-instruct`](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct) **(best)**
- [`ibm-granite/granite-3.3-8b-instruct`](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct)
- [`ibm-granite/granite-4.2-3b`](https://huggingface.co/ibm-granite/granite-4.2-3b)
- [`ibm-granite/granite-4.2-8b`](https://huggingface.co/ibm-granite/granite-4.2-8b)
- [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b)

---

## Usage

### Config

Each run is driven by a JSON config file, normally placed in `configs/`.

Example config with the recommended parameters, saved as `configs/model_dataset.json`. The schema is fixed: every key in the example is required and no other key is accepted. There are no defaults: a missing or unexpected key raises an error at setup. Only these keys accept `null`:

| Key | `null` means |
|---|---|
| `dataset.test_split` | No split name: the test set is held out from the train data. |
| `dataset.fields.*.range` | Numerical fields: no limit on the generated values. `str` fields: free text, any non-empty string is accepted and the field is left out of the validation metrics. |
| `training.fl` | Federated learning disabled. |
| `dp.epsilon` | DP disabled. |
| `generation.extra_constraints` | No extra constraints. |
| `generation.few_shot` | No examples in the prompt. |
| `generation.autofill` | No autofill. |
| `generation.autocompletion` | No autocompletion. |

`dataset.fields.*.range` by type:

| Type | `[]` | `[lo, hi]` | `null` |
|---|---|---|---|
| `int`, `float` | `[min, max]` from the training data | Explicit range | No limit |
| `str` | Categories from the training data | Explicit list of categories | Free text: any non-empty string |

Any other list (e.g. `[1, 2, 3]`) is an error. The range or the categories are checked on the generated records and listed in the prompt schema (the same for training and generation), while `null` lists the field as unconstrained.

`dataset.fields.*.nullable` controls how nulls are handled, in the same way for `int`, `float` and `str`. With `nullable: false` a null in the dataset stops the run, the prompt schema lists the field as not nullable, and a generated record with `null` is discarded (`schema_invalid`). An empty string in a `str` field is always discarded. With `nullable: true`:

| Stage | Behaviour |
|---|---|
| Loading the dataset | A null is kept. Empty cells and NaN are nulls in every type; in `str` fields also the strings `nan`, `none`, `null`, `na`, `n/a` and `""` (case-insensitive); in `int`/`float` fields also non-numeric values. |
| Train and test CSV | Null is an empty cell, for every type. |
| Prompt (training and generation) | The schema table lists the field as nullable, and null records are written as `null`. |
| Generated record | `null` is accepted and skips the range and category checks. |
| Synthetic files | Null is `null` in the JSON and an empty cell in the CSV. |
| Validation | TVD and correlation ignore nulls in numerical columns, and TVD counts a null in a categorical column as the category `"NULL"`. Utility drops the rows with a null target or numerical feature, and treats a null categorical feature as the category `"NULL"`. Privacy drops the rows with any null. |

Local CSV and JSON datasets are read without type inference and converted according to `fields`, so a `str` field such as `00123` keeps its leading zeros and an `int` field keeps full precision above 2^53. The train and test CSVs are read back the same way.

The comments in the example are for documentation only: real JSON files cannot contain them, so remove them in your config.

```jsonc
{
  // Base model to fine-tune.
  "model": {
    // Hugging Face Hub id ("org/model") or local model directory (no trailing slash).
    "name": "org/model",

    // "hf" for a Hub id, "local" for a local directory with the model and tokenizer files (no Hub access).
    "source": "hf"
  },

  // Real dataset to learn from.
  "dataset": {
    // Hugging Face Hub id ("org/dataset") or local .json/.csv file. For local files the extension is part of the name.
    "name": "org/dataset",

    // "hf" loads from the Hub, "local" reads the file in "name" (no splits: it is loaded whole).
    "source": "hf",

    // Split used as train set (required, but ignored for local datasets).
    "train_split": "train",

    // Fraction of the train split to keep, in (0, 1]. Random subsample (seeded by generation.seed); 1 keeps everything.
    "train_fraction": 1,

    // Split used as test set (needed by TSTR utility and MIA privacy metrics). Null means no split name: use it for local datasets (with a split name, train and test would both be the whole file), or to hold out the test set from train_split: train takes train_fraction of the rows, test takes test_fraction of the whole dataset from the remaining rows, so train_fraction + test_fraction must be <= 1.
    "test_split": "test",

    // Fraction to keep, in [0, 1]: of the test split, or of the whole dataset when test_split is null. 0 disables the test set and the metrics that need it.
    "test_fraction": 1,

    // Columns to use: all other columns are dropped, and a listed column missing from the dataset is read as all null and placed after the others. Records are serialised in the dataset's column order, so list the fields in that order (it is also the order "autofill" must follow). See the nullable table above for how nulls are read.
    "fields": {
      // Column name, as in the dataset.
      "age": {
        // Data type: "int", "float" or "str".
        "type": "int",

        // Allowed values, checked on the generated records (see the table above). Here: [min, max] from the training data.
        "range": [],

        // Whether null is allowed, both in the data and in generated records.
        "nullable": false,

        // Target column for the TSTR utility metrics (str = classification, int/float = regression). At most one field. Without a target, TSTR is skipped.
        "is_target": false
      },

      // Same keys for every field. Explicit range: generated values outside [0, 1000] are discarded.
      "price": {
        "type": "float",
        "range": [0, 1000],
        "nullable": true,
        "is_target": false
      },

      // null = free text: any non-empty string is accepted, with no check against the training categories.
      "notes": {
        "type": "str",
        "range": null,
        "nullable": false,
        "is_target": false
      },

      // [] = categorical: the categories are collected from the training data; a list of strings sets them explicitly.
      "category": {
        "type": "str",
        "range": [],
        "nullable": false,
        "is_target": true
      }
    }
  },

  // Prompt construction.
  "prompt": {
    // Categorical fields with more categories than this are listed as unconstrained in the prompt (generated values are still checked against the allowed categories).
    "max_categories_to_list": 10,

    // Extra tokens added to the estimated longest training sequence; training sequences are padded/truncated to this length.
    "seq_len_safety_margin": 16,

    // System message passed as the "system" role in the chat template. Each item is placed on its own line.
    "system": [
      "You are a synthetic data generator API. Output only a valid JSON object.",
      "No thinking, no reasoning, no explanation, no text before or after.",
      "Any output outside the JSON block is a failure."
    ],

    // User message passed as the "user" role. The schema table (field names, types, nullable flags, allowed values) and the constraints list are appended automatically.
    "user": "Generate exactly one synthetic record.",

    // Validation rules appended to the schema as a bullet list under a "# CONSTRAINTS" heading. Each item is rendered as "- <item>".
    "constraints": [
      "Output must be strictly valid JSON.",
      "Numeric fields must stay within the [min, max] range given in the SCHEMA.",
      "Categorical fields with a value list in the SCHEMA must use exactly one of those values."
    ],

    // Token(s) prepended to the assistant turn to open the JSON block. Used both during training (as the start of each completion) and generation (as the prompt prefix the model continues from).
    "assistant_prefix": "```json\n",

    // Token(s) appended to close the JSON block. The full value (including any leading newline) ends each training completion; its stripped value is the stop string and split delimiter during generation.
    "assistant_suffix": "\n```"
  },

  // LoRA fine-tuning.
  "training": {
    // Training epochs. 0 skips fine-tuning and prompts the base model directly (zero-shot ICL, or few-shot with "generation.few_shot"). With federated learning it is the number of rounds.
    "epochs": 5,

    // Simulated federated learning: null disables it, an integer >= 2 splits the training set into that many equal clients (see "Federated learning" below). Requires epochs >= 1.
    "fl": null,

    // Batch size as a fraction of the training set, in (0, 1): batch_size = round(sample_rate_target * n_rows). With DP it is also the Poisson sampling rate.
    "sample_rate_target": 0.02,

    // [Memory/throughput Tuning only] Samples per forward/backward pass, gradients are accumulated up to the batch size. Without DP, the batch size is rounded up to a multiple of it.
    "max_physical_batch_size": 8,

    // Learning rate at batch size = lr_ref_batch_size. The actual rate is lr_base * log2(1 + batch_size / lr_ref_batch_size).
    "lr_base": 0.0001,

    // Reference batch size for the learning rate scaling.
    "lr_ref_batch_size": 64,

    // AdamW weight decay.
    "weight_decay": 0.0,

    // Per-sample gradient clipping bound. Used only with DP.
    "max_grad_norm": 1.0,

    // LoRA rank.
    "lora_r": 16,

    // LoRA alpha (scaling factor).
    "lora_alpha": 32,

    // LoRA dropout, in [0, 1).
    "lora_dropout": 0.0,

    // Names of the model layers to adapt with LoRA (depend on the model architecture).
    "target_modules": [
      "q_proj",
      "k_proj",
      "v_proj",
      "o_proj"
    ]
  },

  // Differential Privacy (Opacus, RDP accountant).
  "dp": {
    // Target epsilon: a positive number enables DP, null disables it.
    "epsilon": null,

    // delta = 1 / (delta_denominator_factor * n_rows), used only with DP.
    "delta_denominator_factor": 10
  },

  // Synthetic data generation.
  "generation": {
    // Random seed (Python, NumPy, PyTorch and dataset subsampling).
    "seed": 42,

    // Number of valid records to generate (discarded ones are regenerated): "train" = as many as the training set, "test" = as many as the test set (requires "dataset.test_fraction" > 0), or a fixed positive integer.
    "num_samples": "train",

    // [Memory/throughput Tuning only] Records generated in parallel.
    "inference_batch_size": 256,

    // Max tokens generated per record.
    "max_new_tokens": 1024,

    // Sampling temperature, > 0.
    "temperature": 1.0,

    // Nucleus sampling threshold, in (0, 1].
    "top_p": 0.85,

    // Repetition penalty, > 0 (1.0 = none).
    "repetition_penalty": 1.0,

    // When true, generated records that duplicate a training record are discarded.
    "filter_original_duplicates": false,

    // When true, generated records that duplicate an already generated one are discarded.
    "filter_synthetic_duplicates": true,

    // Sets "enable_thinking" in the chat template (true or false).
    "thinking": false,

    // List of additional free-text constraints appended to the prompt only during generation (after training). Use to steer the already-trained model toward a specific subspace without retraining, e.g. fixing a field value. Null disables it.
    "extra_constraints": [
      "The field 'age' must be exactly 50."
    ],

    // Number of real training records appended to the prompt as examples, after the constraints, only during generation (see "Generation"). A different random sample is drawn for each batch of "inference_batch_size" records. A positive integer, not larger than the training set, e.g. 3 for 3-shot. Not allowed with dp.epsilon. Requires training.epochs to be 0. Null disables it.
    "few_shot": null,

    // Prefills the first fields of each record in the assistant turn, only during generation (see "Generation"). The keys must be the first fields of "dataset.fields", in order, leaving at least one to the model. A value is used as is, [] takes it from a random training record, [min, max] (int, float) or a list of categories (str) draws at random. Values must match the field type and domain. Null disables it.
    "autofill": {
      "age": [],
      "price": 99.5
    },

    // Regenerates the training or test set: the fields before the listed ones are taken from each real record and written in the assistant turn, the model completes the listed ones (see "Generation"). A single key, "train" or "test", whose value is the list of the last fields of "dataset.fields", in order. Requires "num_samples" equal to the key, and cannot be used with "autofill". Null disables it, e.g. {"train": ["price", "target"]}.
    "autocompletion": null
  }
}
```

> **GPU VRAM & Out-Of-Memory (OOM) Tuning:**
> On machines with limited GPU memory, only two parameters need to be modified to avoid OOM errors:
> - `training.max_physical_batch_size` (e.g. reduce to `4`, `2`, or `1`): samples processed per micro-batch during fine-tuning. Gradients are accumulated up to the logical batch size, so lowering this reduces training VRAM while keeping the batch size (without DP, up to the rounding to a multiple of it).
> - `generation.inference_batch_size` (e.g. reduce to `128`, `64`, or `32`): records generated in parallel during the inference phase. Lowering this reduces peak VRAM during synthetic record generation.
>
> These are the only two throughput/memory-tuning parameters; all other hyper-parameters can remain untouched.

The config filename is free, e.g. `run1.json`. It is the only thing derived from the name: the adapter is saved as `data/adapters/{name}_adapter/` and the synthetic files as `data/synthetics/{name}_synthetic.json` and `.csv`. Everything else (model, dataset, DP, ICL) is read from the config, so the name carries no meaning for the pipeline and the results. Use a descriptive one, since it is the only way to tell the files apart, and keep it unique in `configs/`.

The results stage reads each run from the `config` saved in its synthetic file: `model.name` and `dataset.name` (last segment) group the runs by pair, `dp.epsilon` gives the epsilon, and `training.epochs` set to `0` marks an ICL run, listed as `icl_zero_shot` or, with `generation.few_shot` set to `N`, as `icl_{N}_shot`, instead of `no_dp` or an epsilon.

> The examples in [`configs/`](configs/) are named `{model}_{dataset}[_dp_{epsilon}].json`, e.g. `Qwen3.5-2B_credit_dp_3.json`. It is a convention, not a requirement.

> Datasets (`data/datasets/`), adapters (`data/adapters/`) and synthetic files (`data/synthetics/`) are reused if they already exist. Adapter and synthetic file names derive from the config filename, so after changing a config rename it or delete them. Dataset splits are named after the dataset only, but they are rebuilt automatically when the `dataset` section or `generation.seed` changes (`make reset_data` keeps them). Generation saves the synthetic files every `inference_batch_size * 10` valid records, so an interrupted run can leave a partial one that is reused: delete it to generate again.

> See the examples [here](configs/): the two best models, `Qwen3.5-2B` and `granite-3.3-2b-instruct`, on `credit`, each with no DP and ε = 1, 3, 5, 10.
> 
> The models and datasets used in the configs are collected in the [Hugging Face collection](https://huggingface.co/collections/antoniopelusi/sage).

Files are stored under `data/`:

| Path | Content |
|---|---|
| `data/datasets/` | `{dataset}_train.csv` and `{dataset}_test.csv`, the splits built from the dataset after `train_fraction` and `test_fraction`, and `{dataset}.json`, the `dataset` section and seed they were built with (used to detect when to rebuild them). |
| `data/adapters/` | `{config}_adapter/`, the LoRA adapter and the tokenizer. |
| `data/synthetics/` | `{config}_synthetic.json`: `config`, `derived` values, valid `records`, `discarded` ones with their reason, `timing.seconds` (wall-clock time from process start to the end of Generate) and, after validation, `metrics`. The `.csv` with the same name holds only the valid records, with the same columns and format as `{dataset}_train.csv` and `{dataset}_test.csv`: the shareable version. |
| `data/results/` | The aggregate plots, `results.csv`, `results.pdf` and one `{model}_{dataset}/` folder with the plots of each pair. |

### Entrypoint

`sage.sh` is the only entrypoint, for the CLI and for the GUI. It uses the interpreter in `.venv`: if the virtual environment is missing, it stops and asks to run `make setup` (see [Setup](#setup)).

| Command | Action |
|---|---|
| `./sage.sh <config>.json` | Runs generation and validation on a config. `<config>.json` is the file name inside `configs/` (a relative path is resolved against `configs/`; an absolute path is also accepted). |
| `./sage.sh --results` | Aggregates the runs in `data/synthetics/` into plots, `results.csv` and `results.pdf` (see [Results](#results)). |
| `./sage.sh --gui` | Starts the web interface (see [GUI](#gui)). |
| `./sage.sh --demo` | Runs the demo config from the CLI (see [Demo](#demo)). |
| `./sage.sh --gui --demo` | Starts the web interface in demo mode, with the flags in any order (see [Demo](#demo)). |

The commands cannot be mixed, except `--gui` and `--demo`, which can be given together in any order.

By default the GPU with the most free memory is used. To force a specific GPU, set `CUDA_VISIBLE_DEVICES`:

```bash
CUDA_VISIBLE_DEVICES=1 ./sage.sh <config>.json
```

Use a single GPU index, as multiple GPUs are not supported. If `nvidia-smi` is not available (AMD, macOS), no GPU is selected automatically and PyTorch's default device is used.

### Demo

[`demo/demo.json`](demo/demo.json) is a tiny config (a small subset of `cardio`) that runs the whole pipeline to check the setup. It can be run in two ways, both with the same config and the same cleanup:

| Mode | Command | Behavior |
|---|---|---|
| CLI | `./sage.sh --demo` | Runs generation and validation through [`demo/__main__.py`](demo/__main__.py) and prints the log, with Python warnings muted. |
| GUI | `./sage.sh --gui --demo` | Opens the web interface with the config preselected and loaded into the editor. The config selector and Save are disabled, and Python warnings are muted in the run log. |

The run name is `demo+SmolLM2-135M-Instruct_cardio`: the `demo+` prefix keeps the adapter and the synthetic file apart from real runs. The dataset splits (`cardio_train.csv`, `cardio_test.csv`, `cardio.json`), the adapter and the synthetic files (JSON and CSV) are deleted before and after each run, so nothing is left in `data/`. This includes any `cardio` splits already present.

### Maintenance

Utility targets, all run with `make <target>`:

| Target | Description |
|---|---|
| `reset_venv` | Deletes the `.venv` virtual environment. `make setup` runs it first, then recreates the environment. |
| `lock` | Recompiles `requirements.txt` from `requirements.in` with `uv`, keeping the versions already pinned. |
| `check` | Prints the number of configs, adapters, synthetics and results currently present. |
| `zip_data` | Archives the `data/` directory into `data.tar.gz`. |
| `reset_data` | Deletes `data/adapters/`, `data/synthetics/` and `data/results/` after a confirmation prompt. Datasets in `data/datasets/` are kept. |
| `format` | Sorts imports and formats the Python code with `ruff`, and reformats the JSON files in `configs/`. |

---

## Generation

```mermaid
flowchart LR
    A["<b>setup</b><br/>validate config,<br/>paths, seed"] --> B["<b>load_model</b><br/>base model,<br/>tokenizer"]
    B --> C["<b>load_data</b><br/>train/test splits,<br/>reused if found"]
    C --> D["<b>build_prompt</b><br/>schema table,<br/>constraints"]
    D --> E["<b>setup_finetuning</b><br/>LoRA, DP / FL<br/>(none if epochs = 0)"]
    E --> F["<b>train</b><br/>fine-tunes, or loads the<br/>adapter if found<br/>(none if epochs = 0)"]
    F --> G["<b>generate</b><br/>samples, parses, checks,<br/>keeps num_samples valid<br/>(skipped if the<br/>synthetic file is found)"]
    C -.-> DS[("data/datasets/<br/>train/test CSV, JSON")]
    F -.-> AD[("data/adapters/")]
    G -.-> O[("data/synthetics/<br/>JSON and CSV")]
```

The generation pipeline fine-tunes the model using LoRA on the training split of the dataset. Each record is serialised as a JSON object and provided as the assistant completion in a chat-template prompt; the model learns to generate valid records in that format.

After training, the adapter is saved to `data/adapters/`. The model is then prompted to generate the requested number of synthetic records. Each generated response is parsed and validated against the schema: records with parse errors, wrong schema, out-of-range numerical values, out-of-domain categories, or duplicates (when `filter_original_duplicates` or `filter_synthetic_duplicates` is `true`) are discarded. Accepted records are saved to `data/synthetics/`.

With `generation.few_shot` set to `N`, an `# EXAMPLES` block is appended to the user prompt of the generation, after the `# CONSTRAINTS` ones (including `generation.extra_constraints`). It holds `N` records drawn at random from the training set, each one pretty-printed (indent 2) and wrapped between `prompt.assistant_prefix` and `prompt.assistant_suffix`, as the model must produce it. The sample is redrawn for each batch of `generation.inference_batch_size` records: the records of a batch share the same examples and different batches see different ones. The sampling follows `generation.seed`. It requires `training.epochs` to be `0`, since the examples are not part of the fine-tuning prompt: this is few-shot ICL. They make every prompt longer by about the size of `N` records, and `N` cannot exceed the training set.

With `generation.autofill` set, the first fields of each record are written in the assistant turn after the prefix (e.g. `{"age": 50, "price": 99.5,`) and the model completes the rest, conditioning the generation without retraining. The prefill uses the training serialisation and is prepended to the response before parsing. The keys must be the first fields of `dataset.fields`, in order and without gaps, since the model learned them in that order. Each value can be:

| Value | Prefill |
|---|---|
| scalar, e.g. `"price": 99.5` | Fixed value, the same for every record. |
| `[]` | Value of a random training record, drawn for each generated record. |
| `[min, max]` (int, float) | Random value in the interval (rounded to 4 decimals for float). |
| `["a", "b"]` (str) | Random category from the list. |

For example `{"age": [], "price": 99.5}` fixes `price` and draws `age` from the training data. A wrong order, a wrong type or a value outside the dataset domain (numerical range, or categories of a `str` field) raises an error before training.

With `generation.autocompletion` set, one synthetic record is generated for each record of the chosen set (`"train"` or `"test"`, matching `num_samples`): the fields before the listed ones are copied from the real record into the prefix and the model completes the rest. The listed fields must be the last ones of `dataset.fields`, in order, with at least one field left in the prefix. A discarded record is retried with the same prefix, with no limit, so the output is not in the order of the real set. It is mutually exclusive with `autofill`. The prefix is read from the real records, so with DP the guarantee covers only the generated fields, and only if the prefix fields are public.

When DP is active (`dp.epsilon` is not null), training uses Poisson subsampling and per-sample gradient clipping via Opacus. The achieved epsilon is saved as `derived.epsilon_achieved` in the synthetic file (null if the adapter was reused). The run aborts, without saving the adapter, if the loss becomes non-finite or if the achieved epsilon exceeds `dp.epsilon`. Settings that read the training data outside the DP mechanism are rejected at setup: `range: []` in a field, `filter_original_duplicates: true` and `[]` in `generation.autofill`. `generation.autocompletion` is not rejected: the choice is left to the user (see above).

### Federated learning

With `training.fl` set to an integer K >= 2, the same pipeline simulates federated learning on a single machine. Nothing else changes: same steps, same config, same output files and names.

- **Clients:** the training set is shuffled with `generation.seed` and split into K equal shards (sizes differ by at most one record). The test split is not touched.
- **Rounds:** `training.epochs` is the number of rounds. In each round every client starts from the global LoRA weights, trains for one local epoch on its own shard with a fresh optimizer, and the server averages the LoRA weights weighted by shard size (FedAvg). The final global weights are saved as the adapter, as in the centralized run.
- **Per client values:** `batch_size` and the learning rate are computed on the shard (`sample_rate_target * ceil(n_rows / K)`), so the sampling rate is the same as in the centralized run.
- **With DP:** every client runs DP-SGD on its own shard with its own noise multiplier and RDP accountant, calibrated so that it reaches `dp.epsilon` after all rounds. Shards are disjoint, so the guarantee for any record is that of its client and the global epsilon is the maximum over the clients. `delta` is computed on the whole training set, as in the centralized run.

No new keys are added to `derived`, but some change meaning:

| Key | With `training.fl` |
|---|---|
| `batch_size`, `learning_rate`, `sample_rate`, `sigma` | Per client (`sigma` is the maximum over the clients). |
| `epsilon_achieved` | Maximum over the clients: the record-level guarantee of the whole run. |
| `delta`, `max_seq_len` | Same as centralized. |

The number of clients is read from the `config` saved in the synthetic file. The filename is free: use a name that tells federated runs apart, e.g. `model_dataset_dp_3_fl.json`.

---

## Validation

```mermaid
flowchart LR
    A["<b>setup</b><br/>paths and columns<br/>from the synthetic file"] --> B["<b>load_data</b><br/>train, test,<br/>synthetic"]
    B --> C["<b>fidelity</b><br/>TVD, correlation"]
    C --> D["<b>utility</b><br/>TSTR, TRTR"]
    D --> E["<b>privacy</b><br/>DCR, QI, MIA"]
    E --> F["<b>save_results</b><br/>writes <code>metrics</code>,<br/>prints the summary"]
    S[("data/synthetics/<br/>JSON")] -.-> A
    DS[("data/datasets/<br/>train, test CSV")] -.-> B
    F -.-> S
```

Validation loads the train and test splits from `data/datasets/` and the synthetic file produced by generation, computes the fidelity, utility and privacy metrics below and writes them under the `metrics` key of the synthetic file in `data/synthetics/`. It ends by printing the summary the GUI shows: six headline values (Reliability, Fidelity, Utility, Privacy, Eps. achieved, Time) followed by the main metrics. The counts, averages and ratings derived from these metrics are described in [Results](#results). Free-text `str` fields (`range: null`) are left out of the fidelity, utility and privacy metrics: they are not counted in the TVD, not used as features and not encoded in DCR or the quasi-identifier search.

In the synthetic file the metrics are grouped as `fidelity` (`tvd`, `correlation`), `utility` (`metric_name`, and `tstr_*` and `trtr_*` with `mean` and `std`) and `privacy` (`dcr_*`, `qi_*`, `dup_orig_count`, `dup_synt_count`, `direct_excluded`, `dcr_mia`, `dcr_mia_num`, `dcr_mia_cat`). The tables below name the metrics as in `results.csv`, which flattens them (e.g. `corr_max_error`, `mia_auc`).

### Fidelity

| Metric | Question | Datasets & Calculation | Range | Direction |
|---|---|---|---|---|
| `tvd` (numerical / categorical / total) | Does the synthetic data reproduce the marginal distributions of all columns? | `train`, `synthetic` — Total Variation Distance $\text{TVD} = \frac{1}{2}\sum \lvert P_i - Q_i \rvert$ between empirical probability distributions $P$ (`train`) and $Q$ (`synthetic`). For numerical columns, $P$ and $Q$ are computed over 50 equal-width bins spanning $[\min(\text{train}\cup\text{synthetic}), \max(\text{train}\cup\text{synthetic})]$ (nulls are ignored). For categorical columns, $P$ and $Q$ are normalized category frequencies over the union of unique categories (nulls treated as `"NULL"`). `total` is the arithmetic mean across all column TVDs; `numerical` and `categorical` are the means over their respective column subsets. | [0.00, 1.00] | 0.00 = perfect match, higher = worse |
| `corr` (max_error / total_error) | Does the synthetic data preserve the Pearson correlation structure? | `train`, `synthetic` — Computes the Pearson correlation matrix $R$ across all numerical columns for both datasets. `max_error` is $\max_{i < j} \lvert R_{ij}^{\text{train}} - R_{ij}^{\text{synthetic}} \rvert$; `total_error` is $\sum_{i < j} \lvert R_{ij}^{\text{train}} - R_{ij}^{\text{synthetic}} \rvert$ over all off-diagonal upper-triangular column pairs. | max_error [0.00, 2.00], total_error [0.00, +∞) | 0.00 = perfect, higher = worse; n/a if fewer than 2 numerical columns |
| `corr_worst_pair` | Which variable pair has the worst correlation preservation? | `train`, `synthetic` — Identifies the column pair $(i, j)$ corresponding to $\operatorname{argmax}_{i < j} \lvert R_{ij}^{\text{train}} - R_{ij}^{\text{synthetic}} \rvert$. | col1 ↔ col2 | n/a if fewer than 2 numerical columns |

### Utility

| Metric | Question | Datasets & Calculation | Range | Direction |
|---|---|---|---|---|
| `tstr` / `trtr` (tree / lr / rf / mlp) | Can models trained on synthetic data (TSTR) or real data (TRTR) predict the target on real data? | `synthetic` (train models), `test` (evaluate models), `train` (preprocessing reference & TRTR baseline) — Trains 4 ML models across 10 random seeds on `synthetic` data (TSTR, Train on Synthetic Test on Real) and tests them on the real `test` set. Numerical features are min-max scaled and categorical features are encoded, both fitted on `train`: Decision Tree and Random Forest use ordinal encoding (unseen categories get a new code) and unclipped scaling, so values outside the `train` range fall outside $[0, 1]$; Logistic Regression / Ridge and MLP use one-hot encoding (unseen categories ignored) and scaling clipped to $[0, 1]$. Regression targets are standardized with `train` mean/std. Evaluates Decision Tree (`max_depth=28`), Random Forest (`max_depth=28`), Logistic Regression (`max_iter=1000`) / Ridge (`max_iter=500`), and MLP (`max_iter=500`, with early stopping when the training set is large enough for a 10% validation split). Reports the mean and std across seeds for macro F1 (classification) or $R^2$ (regression). Rows with a null target or numerical feature are dropped and a null categorical feature is the category `"NULL"`; for classification, `test` and `synthetic` rows whose label is not in `train` are dropped too. (TRTR models are trained on `train` and tested on `test`). | classification: macro F1 [0.00, 1.00]; regression: R² (−∞, 1.00] | higher = better; n/a if no target column |

### Privacy

Rows containing nulls are dropped before computing the privacy metrics.

| Metric | Question | Datasets & Calculation | Range | Direction |
|---|---|---|---|---|
| `dcr` (synt_to_train / train_mean / ratio) | How do synthetic-to-train distances compare to train-to-train distances? | `train`, `synthetic` — One-hot encodes categoricals and scales all features with `StandardScaler` (fitted on `train`). Computes Euclidean Distance to Closest Record (DCR): `synt_to_train` is the mean Euclidean distance from each `synthetic` record to its 1st nearest neighbor in `train`; `train_mean` is the mean Euclidean distance from each `train` record to its 2nd nearest neighbor in `train` (excluding itself). `ratio` is $\text{mean}(d_{\text{synt}\to\text{train}}) / \text{mean}(d_{\text{train}\to\text{train}})$. | ratio [0.00, +∞) | ratio > 1.00 = safe, ratio < 1.00 = memorisation risk |
| `qi_count` (train / synt) | How many quasi-identifier column combinations violate k=5 anonymity? | `train`, `synthetic` — Classifies the categorical columns (HIPAA identifier list plus age, gender, job and national identity) and excludes as direct identifiers those whose best-matching type is SSN, email, person, URI, IP, IBAN, credit card, phone, SWIFT, national identity or postal address in at least 10% of values, then applies the Brute-force quasi-identifier algorithm with pruning on categorical features to count all minimal column subsets where at least one equivalence class has fewer than $k=5$ records. Evaluated independently on `train` and `synthetic`; the excluded columns and the subsets found are saved as `direct_excluded`, `qi_train` and `qi_synt`. | [0, +∞) | 0 = fully k-anonymous, higher = more re-identification risk |
| `dup_count` (orig / synt) | How many exact duplicates of the training set or repeated synthetic records were generated? | `train`, `synthetic` — For `orig` (`dup_orig_count`), counts exact duplicates of training records: when `filter_original_duplicates` is `true`, records discarded with reason `"duplicate_original"`; when `false`, synthetic records that match a training record. For `synt` (`dup_synt_count`), counts exact duplicates among synthetic records: when `filter_synthetic_duplicates` is `true`, records discarded with reason `"duplicate_synthetic"`; when `false`, repeated synthetic records beyond the first occurrence. | [0, +∞) | 0 = no duplicates, higher = more memorisation or mode collapse |
| `mia_auc` (joint / numerical / categorical) | Can an attacker distinguish training members from non-members using synthetic distances? | `train` (members), `test` (non-members), `synthetic` (reference) — Features are one-hot encoded and standardized (`StandardScaler` fitted on `train`). `train` and `test` are balanced to equal size $N$. For each member and non-member, computes Euclidean distance $d$ to its 1st nearest neighbor in `synthetic`; anomaly score is $-d$. Computes the Area Under the ROC Curve (ROC-AUC) predicting membership labels (1 = `train`, 0 = `test`). Computed for all columns (`joint`), numerical only, and categorical only. | [0.00, 1.00] | 0.50 = no leakage, 1.00 = full memorisation |
| `mia_accuracy` (joint / numerical / categorical) | At the optimal decision threshold, how accurately can membership be inferred? | `train` (members), `test` (non-members), `synthetic` (reference) — Uses the same DCR-based scoring and balanced datasets as `mia_auc`. Evaluates classification accuracy at the optimal decision threshold maximizing Youden's index $(J = \text{TPR} - \text{FPR})$ on the ROC curve. Computed for all columns (`joint`), numerical only, and categorical only. | [0.00, 1.00] | 0.50 = no leakage, higher = worse |
| `mia_tpr_at_fpr_01` (joint / numerical / categorical) | At FPR=0.1%, what percentage of real members are correctly identified? | `train` (members), `test` (non-members), `synthetic` (reference) — Uses the same DCR-based scoring and balanced datasets as `mia_auc`. Measures the True Positive Rate (percentage of real `train` members correctly identified) at a False Positive Rate threshold of $\le 0.1\%$. Computed for all columns (`joint`), numerical only, and categorical only. | [0.00, 100.00] | 0.1% = no leakage, higher = worse |
| `mia_tpr_at_fpr_1` (joint / numerical / categorical) | At FPR=1%, what percentage of real members are correctly identified? | `train` (members), `test` (non-members), `synthetic` (reference) — Uses the same DCR-based scoring and balanced datasets as `mia_auc`. Measures the True Positive Rate (percentage of real `train` members correctly identified) at a False Positive Rate threshold of $\le 1.0\%$. Computed for all columns (`joint`), numerical only, and categorical only. | [0.00, 100.00] | 1.0% = no leakage, higher = worse |

---

## Results

`./sage.sh --results` processes everything in `data/synthetics/` in three steps:

```mermaid
flowchart LR
    P["<b>Pair</b><br/>each model/dataset"] --> A["<b>Aggregate</b><br/>all runs"] --> D["<b>PDF</b><br/>aggregate plots"]
    S[("data/synthetics/<br/>*.json")] -.-> P
    S -.-> A
    P -.-> PO[("data/results/{model}_{dataset}/<br/>SVG plots")]
    A -.-> AO[("data/results/<br/>SVG plots, results.csv")]
    D -.-> DO[("data/results/<br/>results.pdf")]
```

**Pair** iterates over each unique (model, dataset) combination and produces, for each pair, a set of SVG plots across all its runs (ICL zero-shot or N-shot, no DP and each epsilon): fidelity (TVD, correlation error), utility (TSTR scores of the four models against the `train` baseline), and privacy (DCR ratio and absolute distances, quasi-identifier count, MIA AUC, accuracy and TPR at 0.1% and 1% FPR). Plots are saved to `data/results/{model}_{dataset}/`.

**Aggregate** collects all runs across all pairs into a single view and produces, for each dataset, SVG plots comparing models side by side across privacy levels: TVD total, correlation max error, TSTR average utility, DCR ratio and MIA AUC. Each plot is saved twice to `data/results/` (e.g. `fidelity_tvd_{dataset}.svg`): with the default axis, and as `..._dynamic.svg` without the `icl_*` runs and with the y axis shared by all datasets.

**PDF** compiles the aggregate plots in `data/results/` (both the default and the `_dynamic` versions, not those of the single pairs) into a report saved to `data/results/results.pdf`, grouped in Fidelity, Utility and Privacy sections.

It also writes `data/results/results.csv`, one row per run: the scalar metrics saved by validation (not the lists `qi_train`, `qi_synt` and `direct_excluded`, which stay in the synthetic file) plus the derived columns below. The `epsilon` column is `icl_zero_shot`, `icl_{N}_shot`, `no_dp` or the epsilon from the config. Files in `data/synthetics/` that are not valid synthetic JSON files (for example a partial one) are skipped. Runs are identified by the model, dataset and epsilon (or ICL label) in their config, so two synthetic files with the same ones cannot be plotted together: delete or move one of them.

| Column | Calculation |
|---|---|
| `total_attempts` | Valid plus discarded records of the synthetic file. |
| `discarded_count` | Records in `discarded`: parse errors, schema mismatches, values outside the numerical range or the categories, and duplicates (see [Generation](#generation)). |
| `discarded_pct` | `100 * discarded_count / total_attempts`. |
| `tstr_avg_mean`, `trtr_avg_mean` | Mean of the four model means (tree, lr, rf, mlp). |
| `fidelity_rating` | `100 * (1 - tvd_total)` |
| `utility_rating` | `100 * tstr_avg_mean / trtr_avg_mean`: the TSTR average relative to the TRTR average. |
| `privacy_rating` | `100 * (1 - 2 * abs(mia_auc - 0.5))`, with the joint `mia_auc`. |
| `avg_rating` | Mean of the available ratings. |

Ratings are rounded to 2 decimals (higher is better) and clipped to [0, 100], except the utility rating, which is not clipped and can exceed 100 when TSTR outperforms TRTR. A derived column is empty when its inputs are missing. The summary printed by validation and shown in the GUI uses the same formulas, plus Reliability, `100 * valid / total_attempts`, which is not in the CSV.

---

## GUI

A minimal web interface is available in `gui/`, started with `./sage.sh --gui` (see [Entrypoint](#entrypoint)). It serves the interface at `http://127.0.0.1:8080` and opens it in the default browser. Pick a config from `configs/` to fill the editor, or write one from scratch; edit it and save it into `configs/`, run the pipeline and follow its stages and log in real time. Nothing is stored: restarting the page clears everything. The status badge in the header turns into **Stop** on hover while a run is in progress (after a confirmation the run is stopped), and into **Restart** once the run has finished, failed or been stopped. Reloading the page during a run also asks for confirmation and stops the run.

With `--demo` the interface runs in demo mode (see [Demo](#demo)).

A static simulation of the interface is available at [antoniopelusi.github.io/sage](https://antoniopelusi.github.io/sage).

---

## Project structure

```
sage.sh                     # entry point — checks .venv, then runs <config>, --results, --gui or --demo
gui.py                      # GUI entry point
generation.py               # generation entry point
validation.py               # validation entry point
results.py                  # results entry point
Makefile                    # setup, reset_venv, lock, zip_data, reset_data, check, format
requirements.in             # direct dependencies
requirements.txt            # pinned dependencies installed by make setup
generation/
  __init__.py               # Generation class
  setup.py                  # GPU selection, config loading and validation, path setup, seed
  load_data.py              # local or HF → train/test CSV splits
  device.py                 # picks cuda, mps or cpu and wraps memory helpers
  load_model.py             # loads the base model and tokenizer
  template.py               # renders the chat template
  build_prompt.py           # prompt construction and schema block
  setup_finetuning.py       # LoRA config, optimizer, DP wrapper (Opacus)
  train.py                  # fine-tuning loop with tqdm
  generate.py               # inference loop, record validation, save JSON and CSV
validation/
  __init__.py               # Validation class
  setup.py                  # resolves paths from synthetic file, identifies num/cat columns
  load_data.py              # loads train, test and synthetic DataFrames
  fidelity.py               # TVD and correlation matrix error
  utility.py                # TSTR/TRTR across 4 models × 10 seeds
  privacy.py                # DCR, quasi-identifier count, DCR-MIA
  save_results.py           # writes metrics into the synthetic JSON file and prints the summary
results/
  __init__.py               # PairResults, AggregateResults and PDFResults classes
  _common.py                # run identity read from the config, and helpers
  _plot.py                  # shared plot style and helpers
  pair_setup.py             # scans data/synthetics/, resolves pairs
  pair_load_data.py         # loads the synthetic JSON files of a pair
  pair_fidelity.py          # per-pair fidelity SVG plots
  pair_utility.py           # per-pair utility SVG plots
  pair_privacy.py           # per-pair privacy SVG plots
  pair_save_results.py      # lists the per-pair plots written to data/results/{model}_{dataset}/
  aggregate_setup.py        # resolves the aggregate plots dir and results.csv path
  aggregate_load_data.py    # loads all synthetic JSON files, derives counts, averages and ratings
  aggregate_fidelity.py     # cross-model fidelity SVG plots
  aggregate_utility.py      # cross-model utility SVG plots
  aggregate_privacy.py      # cross-model privacy SVG plots
  aggregate_save_results.py # writes results.csv and lists the aggregate plots
  pdf_setup.py              # resolves the results dir and results.pdf path
  pdf_build.py              # compiles aggregate plots into results.pdf
configs/
  *.json                    # example configs: Qwen3.5-2B and granite-3.3-2b-instruct on credit, six variants each
demo/
  __main__.py               # CLI demo: runs generation and validation on demo.json, then cleans up
  demo.json                 # tiny config run by --demo (CLI and GUI)
supplementary/
  configs/                  # configs of all tested models × 4 datasets × 6 variants
  appendix.pdf              # supplementary material (prompt, config keys, full results)
data/
  datasets/                 # train and test splits (CSV) and split fingerprint (JSON)
  adapters/                 # LoRA adapters and tokenizers
  synthetics/               # synthetic JSON files with records and metrics, and CSV files with only the records
  results/                  # SVG plots, results.csv and results.pdf
docs/                       # static simulation of the GUI (GitHub Pages)
gui/
  __init__.py               # package marker
  app.py                    # NiceGUI page and run logic
  configs.py                # list, read and save configs
  pipeline.py               # derives stage status from the log
  results.py                # run summary (also printed by validation), synthetic file path, demo artifacts
  runner.py                 # runs sage.sh and streams its output
  style.css                 # dark theme
  assets/                   # logo.svg and Roboto fonts (woff2)
```

---

<p align="center">
  &copy;
  <a href="https://antoniopelusi.github.io">
    Antonio Pelusi
  </a>
</p>