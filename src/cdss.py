"""Shared code for the AI-Driven Clinical Decision Support System (CDSS).

Data loading, the preprocessing pipeline, a scikit-learn compatible PyTorch MLP,
and clinical evaluation metrics. Imported by notebooks/CDSS_Heart_Disease.ipynb.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
           "exang", "oldpeak", "slope", "ca", "thal", "num"]
SITES = {"cleveland": "Cleveland", "hungarian": "Hungary",
         "switzerland": "Switzerland", "va": "VA Long Beach"}

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]
DROPPED = ["ca"]  # >60% missing overall, absent at 3 of 4 sites

FEATURE_LABELS = {
    "age": "Age (years)", "sex": "Sex (1 = male)", "cp": "Chest pain type",
    "trestbps": "Resting BP (mm Hg)", "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120", "restecg": "Resting ECG",
    "thalach": "Max heart rate (bpm)", "exang": "Exercise-induced angina",
    "oldpeak": "ST depression (oldpeak)", "slope": "ST slope",
    "ca": "Major vessels (fluoroscopy)", "thal": "Thallium stress test",
}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


# ----------------------------------------------------------------------------- data
UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.{}.data"


def load_raw(data_dir: str | Path) -> pd.DataFrame:
    """Load the four UCI 'processed' files into one DataFrame with a `site` column.
    Any file not yet in data_dir is downloaded from the UCI repository first."""
    from urllib.request import urlretrieve
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for key, name in SITES.items():
        path = data_dir / f"processed.{key}.data"
        if not path.exists():
            print(f"Downloading {path.name} from the UCI repository ...")
            urlretrieve(UCI_URL.format(key), path)
        df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
        df["site"] = name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Recode physiologically impossible zeros as missing and build the binary target."""
    df = df.copy()
    df.loc[df["chol"] == 0, "chol"] = np.nan        # 172 rows, mostly Switzerland
    df.loc[df["trestbps"] == 0, "trestbps"] = np.nan  # 1 row
    df["target"] = (df["num"] > 0).astype(int)
    return df


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """Stratified hold-out split on target x site so every hospital is in both sets."""
    strata = df["target"].astype(str) + "_" + df["site"]
    return train_test_split(df, test_size=test_size, stratify=strata, random_state=seed)


def features(df: pd.DataFrame) -> pd.DataFrame:
    return df[NUMERIC + BINARY + CATEGORICAL]


# --------------------------------------------------------------------- preprocessing
def make_preprocessor(indicators: bool = False) -> ColumnTransformer:
    """Imputation + scaling + one-hot encoding. Fitted only inside training folds.

    `indicators=False` by default: missingness in this dataset is driven by which
    hospital collected the record (e.g. cholesterol is missing for every Swiss
    patient, and 93% of them have disease), so missing-value flags would let the
    model learn a site shortcut rather than clinical signal.
    """
    numeric = SkPipeline([("impute", SimpleImputer(strategy="median",
                                                   add_indicator=indicators)),
                          ("scale", StandardScaler())])
    binary = SimpleImputer(strategy="most_frequent")
    categorical = SkPipeline([("impute", SimpleImputer(strategy="most_frequent",
                                                       add_indicator=indicators)),
                              ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                       sparse_output=False))])
    return ColumnTransformer([("num", numeric, NUMERIC),
                              ("bin", binary, BINARY),
                              ("cat", categorical, CATEGORICAL)],
                             verbose_feature_names_out=False)


# ------------------------------------------------------------------------ Torch MLP
class _MLP(nn.Module):
    def __init__(self, n_in: int, hidden: tuple[int, ...], dropout: float):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))  # logit
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """Feed-forward network in PyTorch, wrapped for scikit-learn.

    Trained with binary cross-entropy (BCEWithLogitsLoss) and Adam with L2 weight
    decay. Early stopping monitors loss on an internal stratified validation split
    taken from the training data only; the best weights are restored at the end.
    """

    def __init__(self, hidden=(64, 32), dropout=0.3, lr=1e-3, weight_decay=1e-4,
                 batch_size=32, max_epochs=300, patience=25, val_size=0.15,
                 random_state=SEED):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_size = val_size
        self.random_state = random_state

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=self.val_size, stratify=y, random_state=self.random_state)
        X_tr, y_tr = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
        X_val, y_val = torch.from_numpy(X_val), torch.from_numpy(y_val)

        self.model_ = _MLP(X.shape[1], tuple(self.hidden), self.dropout)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        gen = torch.Generator().manual_seed(self.random_state)

        best, best_state, wait = np.inf, None, 0
        self.history_ = {"train_loss": [], "val_loss": []}
        for epoch in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(len(X_tr), generator=gen)
            running = 0.0
            for i in range(0, len(X_tr), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model_(X_tr[idx]), y_tr[idx])
                loss.backward()
                opt.step()
                running += loss.item() * len(idx)
            self.model_.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model_(X_val), y_val).item()
            self.history_["train_loss"].append(running / len(X_tr))
            self.history_["val_loss"].append(val_loss)
            if val_loss < best - 1e-4:
                best, wait = val_loss, 0
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.model_.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmin(self.history_["val_loss"])) + 1
        return self

    def predict_proba(self, X):
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(np.asarray(X, dtype=np.float32)))
        p = torch.sigmoid(logits).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# -------------------------------------------------------------------------- metrics
def threshold_for_sensitivity(y_true, prob, target: float = 0.90) -> float:
    """Highest threshold whose sensitivity is still >= target (fewest false alarms)."""
    for t in np.round(np.arange(0.95, 0.0, -0.01), 2):
        if recall_score(y_true, (prob >= t).astype(int)) >= target:
            return float(t)
    return 0.01


def clinical_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, pred),
        "Precision (PPV)": precision_score(y_true, pred, zero_division=0),
        "Recall (Sensitivity)": recall_score(y_true, pred, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "NPV": tn / (tn + fn) if (tn + fn) else np.nan,
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, prob) if len(set(y_true)) > 1 else np.nan,
        "PR-AUC": average_precision_score(y_true, prob),
        "Brier": brier_score_loss(y_true, prob),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }
    return out


def bootstrap_ci(y_true, prob, threshold, n_boot=1000, seed=SEED,
                 keys=("ROC-AUC", "Recall (Sensitivity)", "Specificity")) -> dict:
    """Percentile 95% confidence intervals by resampling the test set."""
    rng = np.random.default_rng(seed)
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(set(y_true[idx])) < 2:
            continue
        m = clinical_metrics(y_true[idx], prob[idx], threshold)
        for k in keys:
            draws[k].append(m[k])
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in draws.items()}
