"""Client-local evaluation: every client scores the global model on its own held-out test traffic.

    python scripts/client_local_eval.py                       # FedAvg, all datasets and partitions, 5 seeds
    python scripts/client_local_eval.py --report-only         # only the summary, from clients.csv

The main study scores every client on the common test split (a controlled diagnostic: identical traffic,
different encodings). Here each client instead gets its own test set, drawn from the test split with the
client's own traffic profile: for every class (benign and each attack type), the test flows of that class
are divided among the clients in the same shares as the class's training and validation flows were
(partition.json). A client that never saw a class gets no test flows of it, so client identity is kept
across the time periods. The division depends only on the partition and the seed, so the local- and
federated-scaler runs of the same partition are scored on exactly the same client test sets.

Each client's test set is scored by
  local      the local-scaler run's global model, through the client's own scaler (deployment as run)
  federated  the federated-scaler run's global model, through the shared scaler
  zscore-local / zscore-federated   the same pair for z-score scaling
at the fixed 0.5 threshold of the main results. Nothing is fitted or chosen on test data.

Per client: flows (benign, attack), MCC, ROC-AUC, PR-AUC, attack recall (detection rate), false-positive
rate. MCC and the AUCs are undefined for a client whose test set holds one class only (attack-only
clients): they are left empty and only recall (or FPR) is reported for that client.

Writes results/client_local/clients.csv (one row per client, run and scaler) and report.txt.
"""
import argparse
import json
import os

os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import numpy as np
import pandas as pd

from fmml import config

PARTITIONS = ["iid", "dirichlet-a1", "dirichlet-a0.5", "dirichlet-a0.1"]
SKEW_PARTITIONS = ["benign-even-a0.5", "benign-even-a0.1", "time-blocks"]   # UNSW-NB15 and ToN-IoT only
MIN_CLASS = 30          # robust summary: only clients with at least this many benign and attack test flows
PAIRS = [("local", "federated"), ("zscore-local", "zscore-federated")]


def client_test_sets(partition, attack_test, seed):
    """Indices into the test split for each client: per class, the class's test flows (a seeded random
    permutation) cut in the clients' shares of that class's train+val flows."""
    n_clients = len(partition)
    rng = np.random.default_rng(10_000 + seed)                 # fixed per seed: same sets for every scaler
    parts = [[] for _ in range(n_clients)]
    for c in np.unique(attack_test):
        counts = np.array([p["types"].get(str(c), 0) for p in partition], dtype=float)
        idx = rng.permutation(np.flatnonzero(attack_test == c))
        if counts.sum() == 0:                                  # class absent from train+val: nobody gets it
            continue
        cuts = np.round(np.cumsum(counts / counts.sum())[:-1] * len(idx)).astype(int)
        for k, chunk in enumerate(np.split(idx, cuts)):
            parts[k].extend(chunk.tolist())
    return [np.sort(np.array(p, dtype=int)) for p in parts]


_POOLS = {}


def rebuild_scalers(ds, scaler, part, seed, partition):
    """The run's client scalers, refit exactly as prepare_clients did (seeded partition, deterministic fit):
    for runs whose scalers were not kept on disk (the z-score runs). Checked against partition.json."""
    from sklearn.preprocessing import StandardScaler
    from fmml.data import dirichlet_partition, iid_partition, load_pool, merge_standard_scalers
    if ds not in _POOLS:
        _POOLS[ds] = load_pool(ds)
    X, _, attack, is_val = _POOLS[ds]
    n = len(partition)
    parts = (iid_partition(attack, n, seed) if part == "iid"
             else dirichlet_partition(attack, n, float(part.split("-a")[1]), seed))
    for p, idx in zip(partition, parts):
        assert p["flows"] == len(idx) and p["train"] == int((~is_val[idx]).sum()), f"{ds} {part} seed{seed}: partition differs"
    scalers = [StandardScaler().fit(X[idx[~is_val[idx]]]) for idx in parts]
    assert scaler in ("zscore-local", "zscore-federated"), scaler
    return [merge_standard_scalers(scalers)] * n if scaler == "zscore-federated" else scalers


def metrics(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from fmml.metrics import binary_metrics
    pred = (p > 0.5).astype(int)
    n_att, n_ben = int(y.sum()), int((1 - y).sum())
    out = {"benign": n_ben, "attack": n_att,
           "recall": float(pred[y == 1].mean()) if n_att else np.nan,
           "fpr": float(pred[y == 0].mean()) if n_ben else np.nan}
    if n_att and n_ben:
        out.update(MCC=binary_metrics(y, pred)["MCC"], ROC_AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p))
    else:
        out.update(MCC=np.nan, ROC_AUC=np.nan, PR_AUC=np.nan)
    return out


def measure(args, out_dir):
    import tensorflow as tf
    import fmml.architectures  # noqa: F401  (registers custom layers for saved models)
    from fmml.data import load_scaler, load_split

    rows = []
    for ds in args.datasets:
        X, y, attack = load_split(config.split_path(ds, "test"))
        for part in args.partitions:
            for seed in args.seeds:
                sets = None
                for scaler in [s for pair in PAIRS for s in pair]:
                    res = config.RESULTS_DIR / ds / scaler / part / args.strategy / f"seed{seed}"
                    model_path = config.RUNS_DIR / "models" / ds / scaler / part / args.strategy / f"seed{seed}.keras"
                    if not (res / "partition.json").exists() or not model_path.exists():
                        print("missing", res)
                        continue
                    partition = json.loads((res / "partition.json").read_text())
                    s = client_test_sets(partition, attack, seed)
                    if sets is None:
                        sets = s
                    assert all(np.array_equal(a, b) for a, b in zip(s, sets)), f"{res}: partition differs"
                    model = tf.keras.models.load_model(model_path, compile=False)
                    client_dir = config.RUNS_DIR / "clients" / ds / scaler / part / f"seed{seed}"
                    scalers = ([load_scaler(client_dir, k) for k in range(len(sets))] if client_dir.exists()
                               else rebuild_scalers(ds, scaler, part, seed, partition))
                    for k, idx in enumerate(sets):
                        sc = scalers[k]
                        p = model.predict(sc.transform(X[idx]).astype("float32"), verbose=0, batch_size=8192).ravel()
                        rows.append({"dataset": ds, "partition": part, "seed": seed, "scaler": scaler, "client": k,
                                     **metrics(y[idx], p)})
                    print(f"{ds} {part} seed{seed} {scaler}: done")
                    tf.keras.backend.clear_session()
    pd.DataFrame(rows).to_csv(out_dir / "clients.csv", index=False)


def report(out_dir):
    df = pd.read_csv(out_dir / "clients.csv")
    lines = ["Client-local evaluation: each client's own test traffic (FedAvg, threshold 0.5).", ""]
    for loc, fed in PAIRS:
        sub = df[df.scaler.isin([loc, fed])]
        if sub.empty:
            continue
        lines.append(f"== {loc} vs {fed}")
        g = sub.groupby(["dataset", "partition", "seed", "scaler"])
        run = g.agg(worst_mcc=("MCC", "min"), mean_mcc=("MCC", "mean"), worst_recall=("recall", "min"),
                    worst_auc=("ROC_AUC", "min"), max_fpr=("fpr", "max")).reset_index()
        wide = run.pivot_table(index=["dataset", "partition", "seed"], columns="scaler").dropna()
        for part in PARTITIONS + SKEW_PARTITIONS:
            if part not in wide.index.get_level_values("partition"):
                continue
            w = wide.xs(part, level="partition")
            d = w["worst_mcc"][fed] - w["worst_mcc"][loc]
            lines.append(f"{part:15s} worst MCC {w['worst_mcc'][loc].mean():.2f} -> {w['worst_mcc'][fed].mean():.2f} "
                         f"(better in {int((d > 0).sum())}/{len(d)}); mean MCC {w['mean_mcc'][loc].mean():.2f} -> "
                         f"{w['mean_mcc'][fed].mean():.2f}; worst recall {w['worst_recall'][loc].mean():.2f} -> "
                         f"{w['worst_recall'][fed].mean():.2f}; max FPR {w['max_fpr'][loc].mean():.3f} -> "
                         f"{w['max_fpr'][fed].mean():.3f}")
        for ds in sorted(df.dataset.unique()):
            if ("dirichlet-a0.1" not in wide.index.get_level_values("partition")
                    or ds not in wide.index.get_level_values("dataset")):
                continue
            w = wide.xs(("dirichlet-a0.1", ds), level=("partition", "dataset"))
            if len(w):
                lines.append(f"  a0.1 {ds:10s} worst MCC {w['worst_mcc'][loc].mean():.2f} -> {w['worst_mcc'][fed].mean():.2f}")
        lines += robust(sub, loc, fed)
        lines.append("")
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def robust(sub, loc, fed):
    """Worst client among clients whose own test set holds at least MIN_CLASS benign and MIN_CLASS attack
    flows (MCC of a client with one or two flows of a class is mostly noise), and the recall of
    clients whose test set holds attacks only."""
    lines = [f"  -- robust: clients with >= {MIN_CLASS} benign and >= {MIN_CLASS} attack test flows"]
    ok = sub[(sub.benign >= MIN_CLASS) & (sub.attack >= MIN_CLASS)]
    run = ok.groupby(["dataset", "partition", "seed", "scaler"]).agg(
        worst_mcc=("MCC", "min"), worst_recall=("recall", "min"), clients=("MCC", "size")).reset_index()
    wide = run.pivot_table(index=["dataset", "partition", "seed"], columns="scaler").dropna()
    for part in PARTITIONS + SKEW_PARTITIONS:
        if part not in wide.index.get_level_values("partition"):
            continue
        w = wide.xs(part, level="partition")
        d = w["worst_mcc"][fed] - w["worst_mcc"][loc]
        lines.append(f"  {part:15s} clients/run {w['clients'][loc].mean():4.1f}  worst MCC {w['worst_mcc'][loc].mean():.2f} -> "
                     f"{w['worst_mcc'][fed].mean():.2f} (better in {int((d > 0).sum())}/{len(d)}); worst recall "
                     f"{w['worst_recall'][loc].mean():.2f} -> {w['worst_recall'][fed].mean():.2f}")
        for ds in sorted(w.index.get_level_values("dataset").unique()):
            v = w.xs(ds, level="dataset")
            lines.append(f"      {ds:10s} worst MCC {v['worst_mcc'][loc].mean():.2f} -> {v['worst_mcc'][fed].mean():.2f}; "
                         f"worst recall {v['worst_recall'][loc].mean():.2f} -> {v['worst_recall'][fed].mean():.2f}")
    only = sub[(sub.benign == 0) & (sub.attack > 0)]
    if len(only):
        r = only.groupby("scaler").recall.agg(["mean", "size"])
        lines.append(f"  -- attack-only clients ({int(r['size'].get(loc, 0))} client-runs): mean recall "
                     f"{r['mean'].get(loc, np.nan):.2f} -> {r['mean'].get(fed, np.nan):.2f}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=list(config.DATASETS), default=list(config.DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--partitions", nargs="+", choices=PARTITIONS + SKEW_PARTITIONS,
                        default=PARTITIONS)
    parser.add_argument("--strategy", default="fedavg")
    parser.add_argument("--out", default="client_local", help="results subfolder")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    out_dir = config.RESULTS_DIR / args.out
    out_dir.mkdir(exist_ok=True)
    if not args.report_only:
        measure(args, out_dir)
    report(out_dir)


if __name__ == "__main__":
    main()
