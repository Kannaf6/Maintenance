from pathlib import Path
import numpy as np
import pandas as pd

COLUMNS = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
ID_COLS = ["unit", "cycle"]
FEATURE_COLS = [c for c in COLUMNS if c not in ID_COLS]
RUL_CAP = 125
WINDOW_SIZE = 30

def load_cmapss(data_dir="data/raw", subset="FD001"):
    data_dir = Path(data_dir)
    train_path = data_dir / f"train_{subset}.txt"
    test_path = data_dir / f"test_{subset}.txt"
    rul_path = data_dir / f"RUL_{subset}.txt"
    for p in (train_path, test_path, rul_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run `python download_data.py` and extract the archive."
            )
    train = pd.read_csv(train_path, sep=r"\s+", header=None)
    test = pd.read_csv(test_path, sep=r"\s+", header=None)
    # Some archives contain trailing whitespace columns; retain the expected 26 columns.
    train = train.iloc[:, :26]
    test = test.iloc[:, :26]
    train.columns = COLUMNS
    test.columns = COLUMNS
    rul = pd.read_csv(rul_path, sep=r"\s+", header=None).iloc[:, 0].to_numpy()
    return train, test, rul

def add_train_rul(train):
    df = train.copy()
    max_cycle = df.groupby("unit")["cycle"].max()
    df["RUL"] = df.apply(lambda r: max_cycle.loc[r["unit"]] - r["cycle"], axis=1)
    df["RUL"] = df["RUL"].clip(upper=RUL_CAP)
    return df

def make_train_windows(df, scaler, window_size=WINDOW_SIZE):
    X, y = [], []
    for _, group in df.groupby("unit"):
        group = group.sort_values("cycle")
        values = scaler.transform(group[FEATURE_COLS])
        targets = group["RUL"].to_numpy()
        for end in range(window_size, len(group) + 1):
            X.append(values[end-window_size:end])
            y.append(targets[end-1])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)

def make_test_windows(test, scaler, window_size=WINDOW_SIZE):
    X, unit_ids = [], []
    for unit, group in test.groupby("unit"):
        group = group.sort_values("cycle")
        values = scaler.transform(group[FEATURE_COLS])
        if len(values) >= window_size:
            seq = values[-window_size:]
        else:
            pad = np.repeat(values[:1], window_size-len(values), axis=0)
            seq = np.vstack([pad, values])
        X.append(seq)
        unit_ids.append(int(unit))
    return np.asarray(X, dtype=np.float32), np.asarray(unit_ids, dtype=int)

def test_targets(test, rul, unit_ids):
    # NASA RUL file gives RUL at each test engine's final observed cycle.
    max_unit = int(test["unit"].max())
    if len(rul) < max_unit:
        raise ValueError("RUL file has fewer rows than test engine IDs.")
    final_cycles = test.groupby("unit")["cycle"].max()
    return np.asarray([
        int(rul[u-1]) for u in unit_ids
    ], dtype=np.float32)
