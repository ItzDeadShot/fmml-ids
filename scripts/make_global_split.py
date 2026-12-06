"""Strict forward-in-time split: one global time boundary for all classes.

    python scripts/make_global_split.py                      # all four datasets
    python scripts/make_global_split.py --datasets UNSW-NB15

Takes the flows chosen by build_dataset.py (data/processed/<name>.csv, with their start times) and orders
all of them by start time: the earliest 72% are training, the next 18% validation and the latest 10% test.
Every training flow therefore starts before every validation flow, and every validation flow before every
test flow, across all classes. Flows with the same start time stay in the same period (a boundary is placed
at a timestamp; flows starting exactly at it go to the later period).

The main study splits within each class instead (class-conditional chronological split, build_dataset.py),
which keeps every attack type in every period. Under the global split an attack type can be missing from a
period (an attack that happened only early is never tested; one that happened only late is never trained
on); this is reported, not corrected: data/split-global/<name>_summary.json lists the boundaries and the
flows of every class in every period.

Writes data/split-global/<name>_{train,val,test}.csv (same columns and row order as data/split-data).
"""
import argparse
import json

import numpy as np
import pandas as pd

from fmml import config

FRACTIONS = (("train", 0.72), ("val", 0.18), ("test", 0.10))


def split(name: str):
    df = pd.read_csv(config.ROOT / "data" / "processed" / f"{name}.csv", index_col=0)      # index: raw_row
    columns = list(pd.read_csv(config.ROOT / "data" / "split-data" / f"{name}_test.csv", nrows=0).columns)
    df = df.sort_index()                                                   # raw file order, as split-data
    t = np.sort(df.flow_start_ms.to_numpy())
    b1, b2 = t[int(round(0.72 * len(t)))], t[int(round(0.90 * len(t)))]
    period = np.where(df.flow_start_ms < b1, "train", np.where(df.flow_start_ms < b2, "val", "test"))
    out = config.ROOT / "data" / "split-global"
    out.mkdir(parents=True, exist_ok=True)
    for p, _ in FRACTIONS:
        df.loc[period == p, columns].to_csv(out / f"{name}_{p}.csv", index=False)
    ms = lambda v: pd.to_datetime(int(v), unit="ms").isoformat()
    tab = pd.crosstab(df[config.ATTACK_COL], period).reindex(columns=[p for p, _ in FRACTIONS], fill_value=0)
    summary = {
        "boundaries": {"first_flow": ms(t[0]), "val_from": ms(b1), "test_from": ms(b2), "last_flow": ms(t[-1])},
        "flows": {p: int((period == p).sum()) for p, _ in FRACTIONS},
        "attack_share": {p: round(float(df.loc[period == p, config.LABEL_COL].mean()), 4) for p, _ in FRACTIONS},
        "per_class": {a: {p: int(tab.loc[a, p]) for p, _ in FRACTIONS} for a in tab.index},
        "attack_types_missing": {p: [a for a in tab.index if a != "Benign" and tab.loc[a, p] == 0] for p, _ in FRACTIONS},
        "test_types_unseen_in_training": [a for a in tab.index if a != "Benign" and tab.loc[a, "test"] > 0
                                          and tab.loc[a, "train"] == 0],
    }
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{name}: {summary['flows']}, attack share {summary['attack_share']}; "
          f"test types unseen in training: {summary['test_types_unseen_in_training']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=list(config.DATASETS), default=list(config.DATASETS))
    args = parser.parse_args()
    for name in args.datasets:
        split(config.DATASETS[name])


if __name__ == "__main__":
    main()
