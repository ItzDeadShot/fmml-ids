"""Start time of every flow in the class-conditional chronological split (data/split-data), for the
time-block partition (fmml.data.time_block_partition).

    python scripts/add_split_times.py

The split files hold only the features, the label and the attack type. This repeats build_dataset.py's
split assignment on data/processed/<name>.csv (same flows, with their start times): within each class,
flows ordered by start time (then raw file order), the earliest 72% train, the next 18% validation, the
latest 10% test; rows of each split in raw file order. It then checks that the rows it assigns to each
split are exactly the rows of the split file (features, label and attack type, row by row) before
writing data/split-data/<name>_{train,val,test}_start.npy (start time in ms, one per row).
"""
import numpy as np
import pandas as pd

from fmml import config

SPLITS = (("train", 0.72), ("val", 0.18), ("test", 0.10))


def main():
    for name in config.DATASETS.values():
        df = pd.read_csv(config.ROOT / "data" / "processed" / f"{name}.csv", index_col=0)      # index: raw_row
        split_of = pd.Series("", index=df.index)
        for _, g in df.groupby(config.ATTACK_COL):
            idx = g.index.to_numpy()
            idx = idx[np.lexsort((idx, g.flow_start_ms.to_numpy()))]                         # start time, then file order
            cuts = np.cumsum([int(round(f * len(idx))) for _, f in SPLITS])[:-1]
            for (s, _), part in zip(SPLITS, np.split(idx, cuts)):
                split_of[part] = s
        df = df.sort_index()
        for s, _ in SPLITS:
            path = config.ROOT / "data" / "split-data" / f"{name}_{s}.csv"
            mine = df[split_of.loc[df.index] == s]
            theirs = pd.read_csv(path)
            assert len(mine) == len(theirs), (name, s, len(mine), len(theirs))
            assert np.array_equal(mine[theirs.columns].to_numpy(), theirs.to_numpy()), f"{name} {s}: rows differ"
            np.save(path.with_name(f"{name}_{s}_start.npy"), mine.flow_start_ms.to_numpy(dtype=np.int64))
            print(f"{name} {s}: {len(mine)} rows, start times saved (rows identical to the split file)")


if __name__ == "__main__":
    main()
