# Pipeline Extra — Privacy Evaluation Suite

A standalone testing suite for evaluating empirical privacy leakage of the LoRA-fine-tuned Large Language Models used by the synthetic tabular data generation pipeline.

Both tests read the main project's `configs/`, `data/datasets/` and `data/adapters/` (two levels up) and write their results to `data/results/` inside this folder.

---

## Quick Start

### 1. Installation
Both tests only need the main project's dependencies (`numpy`, `pandas`, `torch`, `transformers`, `peft`, `scikit-learn`, `tqdm`). `requirements.txt` points to the main `requirements.txt`, so this only (re)installs the pinned versions into the project virtual environment:

```sh
make setup
```

### 2. Running Evaluations
Run from this folder. Without `config`, every config in the project's `configs/` is evaluated. With `config`, pass only the config file name (it is resolved inside `configs/`):

| Test Suite | Command (All Configs) | Command (Single Config) |
| :--- | :--- | :--- |
| **Verbatim Memorization** | `make verbatim` | `make verbatim config=<config_file>.json` |
| **LOSS-MIA (Membership Inference)** | `make loss-mia` | `make loss-mia config=<config_file>.json` |

> **Note:** the global CSV is rebuilt from the configs of the current run only. A single-config run of `loss-mia` overwrites `lossmia_results.csv` with one row, and a single-config run of `verbatim` does not write `verbatim_results.csv`. Run the command without `config` to get the full table (cached configs are not recomputed).

---

## Evaluation Tests

---

### 1. Verbatim Record Autocompletion Test (`verbatim/verbatim.py`)

#### Overview & Objective
Evaluates whether the fine-tuned LLM memorizes private training records. The model is prompted with the full production generation context (System prompt, User instructions, Table Schema, and Constraints) along with a partial prefix (default: 50%) of a real record, and greedily autocompletes the remainder ($T=0$, deterministic decoding) to check whether it returns the exact original record.

#### Step-by-Step Methodology
1. **Context & Prompt Setup**:
   * For each config, the standard generation prompt (system + user + schema markdown + constraints + ````json`) is tokenized.
   * A sample of $N = 1,000$ training records and $N = 1,000$ holdout records is drawn (seed 42). Holdout records identical to a training record are excluded.
2. **Prefix Injection**:
   * The first 50% of tokens of the serialized JSON record are provided as the assistant prefix.
3. **Greedy Autocompletion & Exact Matching**:
   * The model autocompletes the remaining tokens greedily.
   * The generated sequence is parsed as JSON and checked for exact equality on every schema field (`int` equal, `float` within $10^{-5}$, `str` equal after trimming, `null` both null).
4. **Baseline Comparison**:
   * The same test on holdout records measures how often a record can be completed just because it is predictable.

#### Options
`verbatim.py` also accepts `--fraction` (prefix fraction, default `0.5`), `-n/--samples` (records per split, default `1000`), `-b/--batch-size` (default `32`) and `--seed` (default `42`). The generation cache is keyed only by split, prefix percentage and sample position: delete `cache.json` after changing `--samples`, `--seed` or the adapter.

#### Output & Results
* **Per config**: `data/results/verbatim/<config>/results.csv` and the generation cache `data/results/verbatim/<config>/cache.json`.
* **Global**: `data/results/verbatim/verbatim_results.csv`, sorted by dataset, model and epsilon (no DP, then decreasing $\varepsilon$).
* **Columns**: `config, prefix_fraction, prefix_pct, train_total, train_matches, train_rate, holdout_total, holdout_matches, holdout_rate, memorization_gap`.
* **Interpretation**:
  * `holdout_rate` is the baseline: completions explained by record predictability, not memorization.
  * `memorization_gap = train_rate − holdout_rate` is the main metric. Near $0$: no detectable memorization; positive: training records are reconstructed more often than unseen ones.

---

### 2. LOSS-MIA — Loss-based Membership Inference Attack (`loss-mia/lossmia.py`)

#### Overview & Objective
Evaluates the model's resistance against the classic **loss-based Membership Inference Attack** (Yeom et al., 2018): an adversary guesses that a record was in the fine-tuning set if the fine-tuned model assigns it a low loss.

#### Step-by-Step Methodology
1. **Sample Selection**: $N = 1,000$ training records (members) and $N = 1,000$ holdout records (non-members) are drawn (seed 42).
2. **Sequence Construction**: each record is formatted exactly as during fine-tuning (chat template with system prompt, user prompt with schema and constraints, and the record as a ```` ```json ```` assistant answer).
3. **Loss Computation**: the loss reproduces the training objective of the generation pipeline:
   * prompt tokens (system + user + ```` ```json ````) and padding are excluded, as in training;
   * the score is the mean next-token cross-entropy (computed in float32) over the record tokens only (record JSON + closing fence + end-of-turn):
     $$\mathcal{L}(x) = -\frac{1}{N_x}\sum_{t \in x} \log p_\theta(x_t \mid x_{<t})$$
   * membership score: $S(x) = -\mathcal{L}(x)$.
4. **Attack Evaluation**: AUC-ROC of $S(x)$ for separating members (label 1) from non-members (label 0).

#### Output & Results
* **Per config**: `data/results/loss-mia/<config>/results.csv`, one row per record with `group, label, sample_id, n_tokens, target_loss, loss_score`. If this file exists, the config is not recomputed (only the AUC is).
* **Global**: `data/results/loss-mia/lossmia_results.csv`, sorted by dataset, model and epsilon, with `config, dataset, dp_epsilon, loss_auc, out_dir`.
* **Interpretation** (`loss_auc` = probability that a random member has a lower loss than a random non-member):
  * **$\text{AUC} \approx 0.5$**: no detectable leakage. With $1,000 + 1,000$ samples, values within about $\pm 0.025$ of $0.5$ are indistinguishable from random guessing.
  * **$\text{AUC} > 0.5$**: members have lower loss than non-members, i.e. memorization / overfitting. Indicatively: $\approx 0.55$ weak, $0.6$–$0.7$ moderate, $> 0.8$ strong leakage.
  * **$\text{AUC} < 0.5$**: not better privacy; usually noise, or a distribution shift between train and holdout.
  * Under Differential Privacy, `loss_auc` is expected to move towards $0.5$ as $\varepsilon$ decreases.
