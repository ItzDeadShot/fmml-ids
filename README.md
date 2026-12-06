# FMML-IDS: Federated learning of NetFlow intrusion detectors under non-IID clients

Code and results for the paper *Local Feature Scaling Silently Breaks Federated Intrusion Detection:
A Measurement Study on NetFlow v3* (under review).

Federated training of binary (benign vs attack) intrusion detectors on four NetFlow v3 datasets
(UNSW-NB15, BoT-IoT, ToN-IoT, CSE-CIC-IDS2018), with 10 simulated clients whose data is IID or
skewed over attack types (Dirichlet α = 1, 0.5, 0.1). The factor studied is where the feature
scaler is fitted: by each client on its own flows (*local*), by the server from the clients'
statistics (*federated*), or on all training flows pooled (*pooled*, a reference no federation
could fit), for quantile and z-score scaling. Everything else is held fixed. The study covers
FedAvg, FedProx and SCAFFOLD, a centralised baseline, and several robustness checks (other
partitions, split protocols and model families, and evaluation on each client's own traffic).

## Repository layout

```
├── src/fmml/
│   ├── config.py              paths, datasets, experiment variant (FMML_EXPERIMENT), per-dataset models
│   ├── data.py                loading, client partitions (IID, Dirichlet, benign-even, time-block), local,
│   │                          federated and pooled scalers (quantile and z-score)
│   ├── architectures.py       model families of the architecture search (FT-Transformer, MLP, CNN, ...)
│   ├── models.py              the chosen model per dataset
│   ├── fl.py                  Flower client and server (FedAvg, FedProx, SCAFFOLD, FedAvg-SGD), per-round recording
│   ├── metrics.py             binary metrics, MCC
│   └── tracking.py            optional Weights & Biases mirror of the results
├── scripts/
│   ├── build_dataset.py       raw NetFlow v3 -> selected flows and time-ordered 72/18/10 splits
│   ├── make_random_split.py   the same flows split at random (comparison)
│   ├── make_global_split.py   one global forward-in-time cut over all classes (usable on UNSW-NB15 only)
│   ├── add_split_times.py     start time of every flow in the main split (for the time-block partition)
│   ├── tune_arch.py           architecture search on the validation split; tree_reference.py for trees
│   ├── train_central.py       centralised baseline
│   ├── run_fl.py              one federated run (dataset, scaler, partition, strategy, seed)
│   ├── choose_mu.py           FedProx mu by validation MCC; choose_lr.py: SCAFFOLD local rate
│   ├── eval_types.py          per-attack-type detection rates, ROC-AUC, PR-AUC
│   ├── calibrate_threshold.py decision threshold from the clients' validation data
│   ├── summarize.py           mean and std over seeds
│   ├── mechanism.py           why the local scaler fails: per-client rank shift, common-encoding re-evaluation
│   ├── check_scaler_merge.py  merged federated scaler vs pooled and exact quantile scalers
│   ├── client_local_eval.py   every client scores the global model on its own later test traffic
│   ├── paired_stats.py        benign-share threshold, per-dataset bootstrap intervals, pooled effect
│   ├── comparable_metrics.py  results in the metrics used by prior work (mean/worst/spread per client)
│   ├── run_queue.py           runs a whole experiment plan (resumable, several jobs at a time)
│   └── wandb_sync.py          mirrors results/ to Weights & Biases
├── results/                   per-run and summarised results; random/, global/, mlp/, cnn1d/: the
│                              split-protocol and model-family checks (same layout as the main study)
└── data/                      not tracked; see data/README.md
```

## Setup

Python 3.10, TensorFlow 2.17 / Keras 3.5, Flower 1.23:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt     # the exact environment of the reported runs (CUDA 12 wheels)
pip install -e .
```

## Reproducing the results

```bash
# 1. Data: place the raw CSVs in data/raw/ (see data/README.md), then
python scripts/build_dataset.py
python scripts/make_random_split.py
python scripts/make_global_split.py --datasets UNSW-NB15
python scripts/add_split_times.py

# 2. Experiments: centralised seeds, FedProx mu selection, the federated grid (5 seeds), evaluation
python scripts/run_queue.py --plans main main:scalers main:scaffold random --parallel 2
# further partitions, the SGD control, the global split and the other model families
python scripts/run_queue.py --plans main:skew main:sgd global mlp cnn1d --parallel 2

# 3. Analyses
python scripts/mechanism.py                  # + --partitions benign-even-a0.5 benign-even-a0.1 time-blocks --out mechanism_skew
python scripts/check_scaler_merge.py
python scripts/client_local_eval.py          # + --partitions ... --out client_local_skew
python scripts/paired_stats.py
python scripts/comparable_metrics.py
```

The plans and what each runs are listed at the top of `scripts/run_queue.py`. In total the study
has 1,308 federated runs and 40 centralised runs.

`run_queue.py` skips finished runs, so it can be stopped and restarted. A plan can be run in parts
(`main:fed`, `main:local`, ...); `--post-gpu` runs the evaluation steps on the GPU. Single runs:

```bash
python scripts/train_central.py --seeds 0 1 2 3 4
python scripts/run_fl.py --datasets UNSW-NB15 --scaler federated --partition dirichlet --alpha 0.1 --strategy fedavg --seed 0
FMML_EXPERIMENT=random python scripts/run_fl.py ...     # the random-split study (results/random/)
```

Each federated run writes `results/<dataset>/<scaler>/<partition>/<strategy>/seed<N>/` (under
`results/<experiment>/` for random, global, mlp and cnn1d):
`summary.json`, `history.csv` (per round), `test_metrics.csv` (per client), `client_updates.csv`
(per client and round: update norm and cosine to the mean update), `partition.json`, and after
evaluation `type_metrics.csv`, `auc.csv`, `calibrated.json`. Aggregated tables:
`results/summary.csv`, `results/type_summary.csv`, `results/mu_selection.csv`. Analyses of the
local scaler and of the scaler merge: `results/mechanism/` (`report.txt`, `scaler_merge.txt`) and
`results/mechanism_skew/`; client-local evaluation: `results/client_local/`, `results/client_local_skew/`;
paired statistics: `results/paired_stats/`. `results/_archive_scaffold_adam/` keeps the discarded first
SCAFFOLD runs with local Adam, which stalled (see `src/fmml/fl.py`).

Runs are not bit-for-bit reproducible across GPUs: re-scoring a model trained on one GPU on another can
flip a handful of test flows (MCC differences up to about 0.001).

## Experiment tracking

With `FMML_WANDB=1` (after `wandb login`), each finished run is also logged to Weights & Biases
(project `fmml-ids`, or `WANDB_PROJECT`); `python scripts/wandb_sync.py` logs runs already on disk.
The files under `results/` remain the record.

## Method

- **Data.** NetFlow v3, 45 flow features; flows de-duplicated, ambiguous feature vectors dropped,
  up to 1M flows per dataset. Class-conditional chronological split: within each class, flows are
  split in time order (72/18/10), so validation and test data are later than the training data of the
  same class. Checks: a random split, and on UNSW-NB15 a global forward-in-time cut.
- **Partitions.** IID and Dirichlet attack-type skew (α = 1, 0.5, 0.1, benign counted as a class); on
  UNSW-NB15 and ToN-IoT also benign-even (benign spread evenly, attack types Dir(α)) and time-block
  (same class mix, one time window per client).
- **Model.** One family for all datasets, FT-Transformer, chosen by a pre-declared rule from an
  architecture search on the validation split (`results/arch/`); each dataset keeps its own tuned
  configuration (`config.MODELS`). The best MLP and 1-D CNN of the search are run as checks.
- **Federated training.** 10 clients, 20 rounds of 1 local epoch; a client's flows keep their split.
  The round is chosen by validation MCC pooled over the clients' confusion counts. FedProx's mu and
  SCAFFOLD's local learning rate are chosen on validation data.
- **Evaluation.** Common-test diagnostic: every client scores the common test split through its own
  scaler; the mean and the worst client are reported. Client-local evaluation: every client scores its
  own later test traffic. The test split plays no part in any choice.
- **Metrics.** MCC is the primary metric; F1, FPR, ROC-AUC and PR-AUC are also reported.

## License

MIT (see `LICENSE`), for the code and the result files in this repository. The NetFlow v3 datasets are
not included; they keep the terms of their publisher (see `data/README.md`).
