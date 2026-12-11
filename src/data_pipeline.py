"""Module 1 - Leakage-free data pipeline.

Run:  python -m src.data_pipeline

* loads the ULB credit-card fraud CSV (downloads it if missing)
* engineers features (log-amount, cyclic hour-of-day) - no label information used
* splits Train/Val/Test with a fixed seed (chronological by default)
* fits the scaler on the TRAIN split only
* saves scaler, class map, feature names, exact split indices and processed arrays
"""
import os
import urllib.request

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils import ensure_dir, load_config, save_json, set_seed

V_COLS = [f"V{i}" for i in range(1, 29)]


# ----------------------------------------------------------------------------- loading
def download_raw(cfg: dict) -> None:
    path = cfg["paths"]["raw_csv"]
    ensure_dir(os.path.dirname(path))
    last_err = None
    for url in cfg["data"]["download_urls"]:
        try:
            print(f"[data] downloading {url} ...")
            urllib.request.urlretrieve(url, path)
            return
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(
        f"Could not download the dataset ({last_err}). Download creditcard.csv from "
        f"https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it at {path}"
    )


def load_raw(cfg: dict) -> pd.DataFrame:
    path = cfg["paths"]["raw_csv"]
    if not os.path.exists(path):
        download_raw(cfg)
    df = pd.read_csv(path)
    needed = set(V_COLS + ["Time", "Amount", cfg["data"]["target_col"]])
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    return df


# ----------------------------------------------------------------------------- features
def engineer_features(df: pd.DataFrame):
    """Row-wise transforms only (no statistics learned from data -> no leakage).

    Raw `Time` is seconds since the first transaction. In a chronological split the test
    period lies outside the training range, so we use time-of-day (cyclic) instead.
    """
    out = df[V_COLS].copy()
    out["log_amount"] = np.log1p(df["Amount"].clip(lower=0))
    hour = (df["Time"] % 86400) / 3600.0
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    return out.astype(np.float32), list(out.columns)


# ----------------------------------------------------------------------------- splitting
def make_split_indices(df: pd.DataFrame, cfg: dict):
    """Return (train_idx, val_idx, test_idx) as arrays of ORIGINAL row positions."""
    seed = cfg["seed"]
    r = cfg["data"]["ratios"]
    assert abs(r["train"] + r["val"] + r["test"] - 1.0) < 1e-9, "ratios must sum to 1"
    y = df[cfg["data"]["target_col"]].values
    n = len(df)
    strategy = cfg["data"]["split_strategy"]

    if strategy == "chronological":
        order = np.argsort(df["Time"].values, kind="stable")
        n_tr = int(n * r["train"])
        n_va = int(n * r["val"])
        return order[:n_tr], order[n_tr:n_tr + n_va], order[n_tr + n_va:]

    if strategy == "stratified":
        idx = np.arange(n)
        tr, rest = train_test_split(idx, test_size=1 - r["train"], stratify=y, random_state=seed)
        rel_test = r["test"] / (r["val"] + r["test"])
        va, te = train_test_split(rest, test_size=rel_test, stratify=y[rest], random_state=seed)
        return np.sort(tr), np.sort(va), np.sort(te)

    raise ValueError(f"unknown split_strategy: {strategy}")


def verify_split(df, tr, va, te, cfg):
    """Integrity checks + a summary table (use it as 'dataset split verification' in the report)."""
    assert len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0, \
        "splits overlap!"
    assert len(tr) + len(va) + len(te) == len(df), "splits do not cover the dataset"
    y = df[cfg["data"]["target_col"]].values
    if cfg["data"]["split_strategy"] == "chronological":
        t = df["Time"].values
        assert t[tr].max() <= t[va].min() and t[va].max() <= t[te].min(), "time order violated"
    rows = []
    for name, idx in [("train", tr), ("val", va), ("test", te)]:
        rows.append({
            "split": name,
            "rows": len(idx),
            "frauds": int(y[idx].sum()),
            "fraud_rate_%": round(100 * y[idx].mean(), 4),
            "time_min": float(df["Time"].values[idx].min()),
            "time_max": float(df["Time"].values[idx].max()),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main build
def build(cfg: dict) -> None:
    set_seed(cfg["seed"])
    df = load_raw(cfg)
    df = df.drop_duplicates().reset_index(drop=True) if cfg["data"].get("drop_duplicates", False) else df
    y = df[cfg["data"]["target_col"]].values.astype(np.float32)

    feats, feat_names = engineer_features(df)
    tr, va, te = make_split_indices(df, cfg)
    summary = verify_split(df, tr, va, te, cfg)
    print(summary.to_string(index=False))

    X = feats.values
    scaler = StandardScaler().fit(X[tr])           # <- fitted on TRAIN ONLY
    Xs = scaler.transform(X).astype(np.float32)

    pre = ensure_dir(cfg["paths"]["preprocessors_dir"])
    joblib.dump(scaler, os.path.join(pre, "scaler.pkl"))
    save_json({"0": "legitimate", "1": "fraud"}, os.path.join(pre, "class_map.json"))
    save_json(feat_names, os.path.join(pre, "feature_names.json"))
    np.savez(os.path.join(pre, "split_indices.npz"), train=tr, val=va, test=te)  # locked for Lab 4
    summary.to_csv(os.path.join(ensure_dir(cfg["paths"]["experiments_dir"]), "split_summary.csv"), index=False)

    ensure_dir(os.path.dirname(cfg["paths"]["processed"]))
    np.savez_compressed(
        cfg["paths"]["processed"],
        X_train=Xs[tr], y_train=y[tr], X_val=Xs[va], y_val=y[va], X_test=Xs[te], y_test=y[te],
    )
    print(f"[data] saved preprocessors -> {pre}, arrays -> {cfg['paths']['processed']}")


def load_splits(cfg: dict) -> dict:
    """Load processed arrays (builds them first if needed). Reused by Lab 4."""
    if not os.path.exists(cfg["paths"]["processed"]):
        build(cfg)
    z = np.load(cfg["paths"]["processed"])
    return {k: z[k] for k in z.files}


if __name__ == "__main__":
    build(load_config())
