"""
data_pipeline.py
Phase 0: time-ordered data pipeline for CIC-IDS2017 (and compatible flow datasets).

Supports two split modes:
  - "temporal"  : first train_frac by time -> train; remainder -> stream (respects causality;
                  this is where concept drift shows up and where the drift/attack experiments live).
  - "stratified": class-balanced random split (a clean sanity check of the detector's raw
                  discriminative power, without the temporal distribution shift).
The StandardScaler is always fit on the training split ONLY (no leakage).
"""
import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def _chrono_key(path):
    """Order CIC-IDS2017 day files chronologically (Mon->Fri, morning before afternoon)."""
    name = os.path.basename(path).lower()
    days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    di = next((i for i, d in enumerate(days) if d in name), 99)
    part = 0 if "morning" in name else (1 if "afternoon" in name else 0)
    return (di, part, name)


def load_cicids(data_dir):
    csv_paths = sorted(glob.glob(os.path.join(data_dir, "*.csv")), key=_chrono_key)
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    frames = []
    for p in csv_paths:
        df = pd.read_csv(p, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _find_label_column(df):
    for cand in ("Label", "label"):
        if cand in df.columns:
            return cand
    return df.columns[-1]


def _find_timestamp_column(df):
    for cand in ("Timestamp", "timestamp"):
        if cand in df.columns:
            return cand
    return None


def preprocess(df):
    label_col = _find_label_column(df)
    ts_col = _find_timestamp_column(df)

    y = df[label_col].astype(str).str.upper().str.strip()
    y = (y != "BENIGN").astype(np.int64).values

    drop_cols = {label_col}
    for c in ("Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP",
              "Source Port", "Src Port", "Destination Port", "Dst Port",
              "Protocol", "Timestamp", "Fwd Header Length.1"):
        if c in df.columns:
            drop_cols.add(c)

    feat_df = df.drop(columns=list(drop_cols), errors="ignore")
    feat_df = feat_df.select_dtypes(include=[np.number])
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan)

    mask = ~feat_df.isna().any(axis=1)
    feat_df = feat_df[mask]
    y = y[mask.values]

    timestamps = None
    if ts_col is not None:
        ts = pd.to_datetime(df.loc[mask, ts_col], errors="coerce")
        if ts.notna().all():
            timestamps = ts.values

    feature_names = list(feat_df.columns)
    X = feat_df.values.astype(np.float32)
    return X, y, feature_names, timestamps


def temporal_order(X, y, timestamps=None):
    if timestamps is not None:
        order = np.argsort(timestamps, kind="stable")
        return X[order], y[order]
    return X, y


def build_dataset(data_dir, train_frac=0.6, split="temporal", seed=42):
    if is_unsw(data_dir):
        return build_dataset_unsw(data_dir, train_frac=train_frac, split=split, seed=seed)
    df = load_cicids(data_dir)
    X, y, feat_names, ts = preprocess(df)

    if split == "stratified":
        idx = np.arange(len(X))
        tr_idx, st_idx = train_test_split(
            idx, train_size=train_frac, random_state=seed, stratify=y)
        tr_idx.sort(); st_idx.sort()
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_st, y_st = X[st_idx], y[st_idx]
    else:  # temporal
        X, y = temporal_order(X, y, ts)
        cut = int(len(X) * train_frac)
        X_tr, y_tr = X[:cut], y[:cut]
        X_st, y_st = X[cut:], y[cut:]

    scaler = StandardScaler().fit(X_tr)   # fit on training split ONLY
    X_tr = scaler.transform(X_tr).astype(np.float32)
    X_st = scaler.transform(X_st).astype(np.float32)

    return {
        "X_train": X_tr, "y_train": y_tr,
        "X_stream": X_st, "y_stream": y_st,
        "feature_names": feat_names, "scaler": scaler,
        "n_features": X_tr.shape[1],
    }


# =========================== UNSW-NB15 support (generalization) ===========================
# UNSW-NB15 has a different schema (Argus/Bro features, categorical proto/service/state,
# a numeric 'label' and an 'attack_cat' family column, and no timestamp). These helpers
# load it, encode categoricals, and impose a family-ordered stream so drift emerges.

_UNSW_FAMILY_SEQ = ["GENERIC", "EXPLOITS", "FUZZERS", "DOS", "RECONNAISSANCE",
                    "ANALYSIS", "BACKDOOR", "SHELLCODE", "WORMS"]


def is_unsw(data_dir):
    for p in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        try:
            cols = pd.read_csv(p, nrows=0).columns
        except Exception:
            continue
        return ("attack_cat" in cols) and ("label" in cols)
    return False


def _unsw_drift_order(y, fam):
    """Attacks appear family-by-family over 'time'; benign is interleaved uniformly."""
    idx = np.arange(len(y))
    benign = list(idx[y == 0])
    attack = []
    for f in _UNSW_FAMILY_SEQ:
        attack += list(idx[(y == 1) & (fam == f)])
    attack += list(idx[(y == 1) & (~np.isin(fam, _UNSW_FAMILY_SEQ))])
    na, nb = len(attack), len(benign)
    out, bi = [], 0
    for ai in range(na):
        out.append(attack[ai])
        while bi < nb and (bi / max(nb, 1)) <= ((ai + 1) / max(na, 1)):
            out.append(benign[bi]); bi += 1
    while bi < nb:
        out.append(benign[bi]); bi += 1
    return np.array(out, dtype=int)


def prepare_unsw(data_dir):
    """Return (X, y, family) for UNSW-NB15, in a drift-inducing order. X is raw (unscaled)."""
    frames = []
    for p in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]

    fam = df["attack_cat"].astype(str).str.upper().str.strip().values
    y = df["label"].astype(np.int64).values

    feat = df.drop(columns=[c for c in ["id", "attack_cat", "label"] if c in df.columns], errors="ignore")
    for c in ["proto", "service", "state"]:                 # encode categoricals -> integer codes
        if c in feat.columns:
            feat[c] = feat[c].astype("category").cat.codes
    feat = feat.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    mask = ~feat.isna().any(axis=1)
    feat, y, fam = feat[mask], y[mask.values], fam[mask.values]

    X = feat.values.astype(np.float32)
    order = _unsw_drift_order(y, fam)
    return X[order], y[order], fam[order]


def build_dataset_unsw(data_dir, train_frac=0.6, split="temporal", seed=42):
    X, y, fam = prepare_unsw(data_dir)
    if split == "stratified":
        from sklearn.model_selection import train_test_split
        idx = np.arange(len(X))
        tr, st = train_test_split(idx, train_size=train_frac, random_state=seed, stratify=y)
        tr.sort(); st.sort()
        X_tr, y_tr, X_st, y_st = X[tr], y[tr], X[st], y[st]
    else:
        cut = int(len(X) * train_frac)
        X_tr, y_tr, X_st, y_st = X[:cut], y[:cut], X[cut:], y[cut:]
    scaler = StandardScaler().fit(X_tr)
    X_tr = scaler.transform(X_tr).astype(np.float32)
    X_st = scaler.transform(X_st).astype(np.float32)
    return {"X_train": X_tr, "y_train": y_tr, "X_stream": X_st, "y_stream": y_st,
            "feature_names": None, "scaler": scaler, "n_features": X_tr.shape[1]}
