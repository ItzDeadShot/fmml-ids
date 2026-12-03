"""Test metrics in the forms the closest prior work reports, recomputed from the stored confusion matrices.

    python scripts/comparable_metrics.py                         # time split (main study)
    FMML_EXPERIMENT=random python scripts/comparable_metrics.py  # random split

Every federated run stores, per client, the confusion matrix of the global model on the shared test
split, encoded with that client's scaler (test_metrics.csv: TN, FP, FN, TP). From it this script
derives, per client: accuracy, precision, recall (detection rate), F1 of the attack class, macro-F1
(mean of the attack- and benign-class F1), weighted F1 (class-support weighted), FPR, balanced
accuracy and MCC. Per run it keeps the mean over clients, the worst client (minimum; maximum for FPR)
and the standard deviation across clients; per configuration the mean and std over seeds. No model is
re-run: the numbers follow from the same confusion matrices as results/summary.csv.

Writes results/comparable_metrics.csv (one row per dataset x scaler x partition x strategy; FedProx and
SCAFFOLD at their chosen mu / local rate, as in summarize.py).
"""
import json

import numpy as np
import pandas as pd

from fmml import config
from summarize import PARTITIONS, chosen_mu_only

LOWER_IS_BETTER = {"FPR"}
NAMES = ["Accuracy", "Precision", "Recall", "F1", "MacroF1", "WeightedF1", "FPR", "BalancedAccuracy", "MCC"]


def from_confusion(t):
    tn, fp, fn, tp = (t[c].astype(float) for c in ["TN", "FP", "FN", "TP"])
    n, pos, neg = tn + fp + fn + tp, tp + fn, tn + fp
    div = lambda a, b: np.where(b > 0, a / b.where(b > 0, 1), 0.0)
    precision, recall = div(tp, tp + fp), div(tp, pos)
    npv, tnr = div(tn, tn + fn), div(tn, neg)
    f1 = div(2 * tp, 2 * tp + fp + fn)
    f1_benign = div(2 * tn, 2 * tn + fn + fp)
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return pd.DataFrame({
        "Accuracy": (tp + tn) / n, "Precision": precision, "Recall": recall, "F1": f1,
        "MacroF1": (f1 + f1_benign) / 2, "WeightedF1": (pos * f1 + neg * f1_benign) / n,
        "FPR": 1 - tnr, "BalancedAccuracy": (recall + tnr) / 2,
        "MCC": div(tp * tn - fp * fn, pd.Series(mcc_den)),
    })


def per_run(t):
    m = from_confusion(t)
    out = {}
    for c in NAMES:
        out[c] = m[c].mean()
        out[f"{c}_worst"] = m[c].max() if c in LOWER_IS_BETTER else m[c].min()
        out[f"{c}_spread"] = m[c].std(ddof=0)
    return out


def load_runs():
    rows = []
    for dataset in config.DATASETS:
        for f in sorted((config.RESULTS_DIR / "central" / dataset).glob("seed*/test_metrics.csv")):
            rows.append({"dataset": dataset, "scaler": "central", "partition": "central", "strategy": "central",
                         "seed": int(f.parent.name[4:]), **per_run(pd.read_csv(f))})
        for f in sorted((config.RESULTS_DIR / dataset).glob("*/*/*/seed*/test_metrics.csv")):
            rows.append({"dataset": dataset, "scaler": f.parents[3].name, "partition": f.parents[2].name,
                         "strategy": f.parents[1].name, "seed": int(f.parent.name[4:]),
                         **per_run(pd.read_csv(f))})
    return pd.DataFrame(rows)


def main():
    runs = chosen_mu_only(load_runs())
    keys = ["dataset", "scaler", "partition", "strategy"]
    cols = [c for c in runs.columns if c not in keys + ["seed"]]
    agg = runs.groupby(keys)[cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.join(runs.groupby(keys).seed.nunique().rename("seeds")).reset_index()
    agg["_d"] = agg.dataset.map({d: i for i, d in enumerate(config.DATASETS)})
    agg["_p"] = agg.partition.map({p: i for i, p in enumerate(PARTITIONS)})
    agg = agg.sort_values(["_d", "scaler", "_p", "strategy"]).drop(columns=["_d", "_p"])
    out = config.RESULTS_DIR / "comparable_metrics.csv"
    agg.to_csv(out, index=False)

    # Consistency with summarize.py (same confusion matrices): MCC, F1 and worst-client MCC must agree.
    summary = pd.read_csv(config.RESULTS_DIR / "summary.csv").merge(agg, on=keys, suffixes=("", "_cm"))
    for a, b in [("MCC_mean", "MCC_mean_cm"), ("F1_mean", "F1_mean_cm"), ("MCC_worst_mean", "MCC_worst_mean_cm")]:
        gap = (summary[a] - summary[b]).abs().max()
        print(f"check {a}: max |summary - recomputed| = {gap:.2e}")
    print(f"{len(agg)} configurations -> {out}")


if __name__ == "__main__":
    main()
