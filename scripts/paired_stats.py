"""Paired statistics: worst client among clients that hold benign traffic, and per-dataset
effect sizes with bootstrap confidence intervals.

    python scripts/paired_stats.py

From the FedAvg runs of the main study (time split, results/<dataset>/<scaler>/<partition>/fedavg/seed<N>):

1. benign_threshold.csv: the worst-client MCC of each run when only clients whose training and validation
   flows are at least a given share benign are counted (0%, 10%, 20%, 50%), local vs federated quantile
   scaler. Shows whether the worst-client loss comes only from attack-only clients.
2. effects.csv: per dataset and partition, the paired difference federated - local in worst-client MCC
   over the 5 seeds: mean, 95% bootstrap interval (resampling seeds), seeds better; the same for the
   z-score pair and for mean-over-clients MCC.
3. report.txt: the tables above, plus the pooled non-IID effect with a dataset-stratified bootstrap
   interval (resample seeds within each dataset and partition), the check of the pooled Wilcoxon test.

The unit of pairing is the seed: a local- and a federated-scaler run with the same seed share the partition
(the same flows on the same clients) and the model initialisation. Seeds are independent draws of both.
"""
import json

import numpy as np
import pandas as pd

from fmml import config

DATASETS = list(config.DATASETS)
PARTITIONS = ["iid", "dirichlet-a1", "dirichlet-a0.5", "dirichlet-a0.1"]
NONIID = PARTITIONS[1:]
PAIRS = [("local", "federated"), ("zscore-local", "zscore-federated")]
SEEDS = range(5)
B = 10_000
RNG = np.random.default_rng(0)


def run(ds, scaler, part, seed):
    d = config.RESULTS_DIR / ds / scaler / part / "fedavg" / f"seed{seed}"
    if not (d / "test_metrics.csv").exists():
        return None
    m = pd.read_csv(d / "test_metrics.csv").set_index("client")["MCC"]
    p = {c["client"]: c for c in json.loads((d / "partition.json").read_text())}
    benign = pd.Series({k: p[k]["types"].get("Benign", 0) / p[k]["flows"] for k in p})
    return m, benign


def boot_ci(x):
    x = np.asarray(x, float)
    means = RNG.choice(x, (B, len(x))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    out = config.RESULTS_DIR / "paired_stats"
    out.mkdir(exist_ok=True)
    lines = []

    # 1. worst client among clients with at least a given benign share
    rows = []
    for ds in DATASETS:
        for part in NONIID:
            for seed in SEEDS:
                loc, fed = run(ds, "local", part, seed), run(ds, "federated", part, seed)
                if loc is None or fed is None:
                    continue
                for thr in (0.0, 0.1, 0.2, 0.5):
                    keep = loc[1][loc[1] >= thr].index
                    if len(keep) == 0:
                        continue
                    rows.append({"dataset": ds, "partition": part, "seed": seed, "min_benign": thr, "clients": len(keep),
                                 "worst_local": loc[0][keep].min(), "worst_federated": fed[0][keep].min()})
    bt = pd.DataFrame(rows)
    bt.to_csv(out / "benign_threshold.csv", index=False)
    lines += ["1. Worst-client MCC counting only clients with at least the given benign share (non-IID FedAvg runs)",
              f"{'min benign':>10s} {'runs':>5s} {'clients/run':>11s} {'local':>6s} {'fed':>6s} {'local worse':>12s} "
              f"{'a0.1 local':>10s} {'a0.1 fed':>9s}"]
    for thr, g in bt.groupby("min_benign"):
        a = g[g.partition == "dirichlet-a0.1"]
        worse = int((g.worst_local < g.worst_federated - 0.02).sum())
        lines.append(f"{thr:>10.0%} {len(g):>5d} {g.clients.mean():>11.1f} {g.worst_local.mean():>6.2f} "
                     f"{g.worst_federated.mean():>6.2f} {worse:>5d}/{len(g):<6d} {a.worst_local.mean():>10.2f} "
                     f"{a.worst_federated.mean():>9.2f}")
    lines.append("")

    # 2. per-dataset effects with bootstrap intervals
    eff = []
    for loc_s, fed_s in PAIRS:
        for ds in DATASETS:
            for part in PARTITIONS:
                d_worst, d_mean = [], []
                for seed in SEEDS:
                    loc, fed = run(ds, loc_s, part, seed), run(ds, fed_s, part, seed)
                    if loc is None or fed is None:
                        continue
                    d_worst.append(fed[0].min() - loc[0].min())
                    d_mean.append(fed[0].mean() - loc[0].mean())
                if not d_worst:
                    continue
                lo, hi = boot_ci(d_worst)
                eff.append({"pair": f"{fed_s}-{loc_s}", "dataset": ds, "partition": part, "seeds": len(d_worst),
                            "worst_diff": np.mean(d_worst), "worst_ci_lo": lo, "worst_ci_hi": hi,
                            "seeds_better": int(np.sum(np.array(d_worst) > 0)), "mean_diff": np.mean(d_mean)})
    ef = pd.DataFrame(eff)
    ef.to_csv(out / "effects.csv", index=False)
    lines.append("2. Paired difference federated - local in worst-client MCC (mean over seeds, 95% bootstrap interval)")
    for pair, g in ef.groupby("pair", sort=False):
        lines.append(f"  {pair}")
        for _, r in g.iterrows():
            lines.append(f"    {r.dataset:10s} {r.partition:15s} {r.worst_diff:+.2f} [{r.worst_ci_lo:+.2f}, {r.worst_ci_hi:+.2f}]"
                         f"  better {r.seeds_better}/{r.seeds}   (mean over clients {r.mean_diff:+.2f})")
    lines.append("")

    # 3. pooled non-IID effect with a stratified bootstrap (seeds resampled within dataset x partition)
    lines.append("3. Pooled non-IID effect, stratified bootstrap (seeds resampled within each dataset and partition)")
    for loc_s, fed_s in PAIRS:
        cells = []
        for ds in DATASETS:
            for part in NONIID:
                d = [fed[0].min() - loc[0].min() for seed in SEEDS
                     if (loc := run(ds, loc_s, part, seed)) is not None and (fed := run(ds, fed_s, part, seed)) is not None]
                if d:
                    cells.append(np.array(d))
        if not cells:
            continue
        point = np.mean(np.concatenate(cells))
        boots = np.mean([RNG.choice(c, (B, len(c))) for c in cells], axis=(0, 2)) if len({len(c) for c in cells}) == 1 \
            else np.array([np.mean(np.concatenate([RNG.choice(c, len(c)) for c in cells])) for _ in range(B)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        lines.append(f"  {fed_s} - {loc_s}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}] over {sum(len(c) for c in cells)} pairs")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
