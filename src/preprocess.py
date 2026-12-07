"""Leakage-aware preprocessing for the 10-minute LoL match dataset.

All learned preprocessing (median imputation and standardization) is fitted on
training data only. Feature engineering itself is deterministic.
"""
import numpy as np
import pandas as pd

TARGET = "blueWins"
ID_COL = "gameId"


def load_data(path):
    """Load the raw dataset without fitting preprocessing on the full dataset."""
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Required target column {TARGET!r} was not found in {path!r}.")
    print(f"Loaded {path}: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Blue win rate: {df[TARGET].mean():.1%}")
    return df


def build_features(df):
    """Build deterministic blue-minus-red features without using the target."""
    feats = {}
    for c in df.columns:
        if c in (TARGET, ID_COL) or c.startswith("red"):
            continue
        if not c.startswith("blue"):
            feats[c] = df[c]
            continue
        base = c[4:]
        if base.endswith("PerMin"):
            continue
        # Prefer the dataset's canonical difference columns over equivalent
        # differences reconstructed from team totals. The source CSV contains
        # exact duplicates for gold and experience differences, plus an exact
        # sign-reversed duplicate between kills and deaths differences.
        if base in {"Deaths"}:
            continue
        if base.endswith("Diff"):
            feats[base] = df[c]
        elif "red" + base in df.columns:
            # blueGoldDiff / blueExperienceDiff already encode these values.
            if base == "TotalGold" and "blueGoldDiff" in df.columns:
                continue
            if base == "TotalExperience" and "blueExperienceDiff" in df.columns:
                continue
            feats[base + "Diff"] = df[c] - df["red" + base]
        else:
            feats[c] = df[c]
    X = pd.DataFrame(feats, index=df.index)
    # Convert any categorical columns to numeric indicators. The dataset's
    # normal 10-minute CSV is numeric, but this keeps the pipeline robust.
    X = pd.get_dummies(X, dtype=float)
    X = X.replace([np.inf, -np.inf], np.nan)
    # Keep a stable feature schema. Constant columns are safe: the scaler
    # assigns them a standard deviation of 1, and CV folds retain same columns.
    return X


def stratified_split(y, fractions=(0.70, 0.15, 0.15), seed=42):
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        a = int(round(fractions[0] * len(idx)))
        b = a + int(round(fractions[1] * len(idx)))
        parts[0].extend(idx[:a])
        parts[1].extend(idx[a:b])
        parts[2].extend(idx[b:])
    return tuple(rng.permutation(np.asarray(p, dtype=int)) for p in parts)


class StandardScaler:
    """Small NumPy scaler, fitted only on the supplied training rows."""
    def fit(self, X, names=None):
        self.mean_ = np.nanmean(X, axis=0)
        self.mean_ = np.where(np.isfinite(self.mean_), self.mean_, 0.0)
        std = np.nanstd(X, axis=0)
        self.std_ = np.where((std == 0) | ~np.isfinite(std), 1.0, std)
        self.names = list(names) if names is not None else None
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def save(self, path):
        payload = {"mean": self.mean_, "std": self.std_,
                   "names": np.asarray(self.names, dtype=str)}
        if hasattr(self, "medians_"):
            payload["medians"] = self.medians_
        np.savez(path, **payload)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            s = cls()
            s.mean_, s.std_, s.names = d["mean"], d["std"], list(d["names"])
            s.medians_ = d["medians"] if "medians" in d.files else np.zeros_like(s.mean_)
        return s


def impute_from_training(X_train, *others):
    """Fit median imputation on X_train and apply it to each supplied matrix."""
    medians = np.nanmedian(X_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    filled = [np.where(np.isnan(X), medians, X) for X in (X_train, *others)]
    return filled


def prepare_data(path, seed=42):
    df = load_data(path)
    y = df[TARGET].to_numpy(dtype=float)
    X_df = build_features(df)
    names = list(X_df.columns)
    X = X_df.to_numpy(dtype=float)

    # Split BEFORE fitting any learned preprocessing.
    tr, va, te = stratified_split(y, seed=seed)
    Xtr_raw, Xva_raw, Xte_raw = X[tr], X[va], X[te]
    medians = np.nanmedian(Xtr_raw, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    Xtr_imp, Xva_imp, Xte_imp = impute_from_training(Xtr_raw, Xva_raw, Xte_raw)
    scaler = StandardScaler().fit(Xtr_imp, names)
    scaler.medians_ = medians

    print(f"Features used ({len(names)}): {names}")
    print(f"Split: train={len(tr)}, val={len(va)}, test={len(te)}")
    return {
        "X_train": scaler.transform(Xtr_imp), "y_train": y[tr],
        "X_val": scaler.transform(Xva_imp), "y_val": y[va],
        "X_test": scaler.transform(Xte_imp), "y_test": y[te],
        # Raw training matrix is used for fold-specific imputation/scaling in CV.
        "X_train_cv": Xtr_raw, "scaler": scaler, "names": names,
    }
