"""
src/utils/metrics.py
---------------------
Evaluation metrics for ACDI-ICS:
  - AUROC, F1, Precision, Recall
  - RUL regression: MAE, RMSE
  - Generative fidelity: MMD, real-vs-synthetic classifier accuracy
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, f1_score, mean_absolute_error
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from typing import Tuple


# ── Classification ────────────────────────────────────────────────────────────

def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return 0.5


def compute_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, zero_division=0))


# ── RUL Regression ────────────────────────────────────────────────────────────

def rul_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def rul_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ── Generative Fidelity ───────────────────────────────────────────────────────

def compute_mmd(
    X_real: np.ndarray,
    X_synth: np.ndarray,
    gamma: float = 1.0,
) -> float:
    """
    Maximum Mean Discrepancy with RBF kernel.
    X_real, X_synth: (N, D) feature matrices.
    """
    def rbf_kernel(A, B, g):
        dists = np.sum((A[:, None] - B[None, :]) ** 2, axis=-1)
        return np.exp(-g * dists)

    K_rr = rbf_kernel(X_real, X_real, gamma).mean()
    K_ss = rbf_kernel(X_synth, X_synth, gamma).mean()
    K_rs = rbf_kernel(X_real, X_synth, gamma).mean()
    return float(K_rr + K_ss - 2 * K_rs)


def real_vs_synthetic_accuracy(
    X_real: np.ndarray,
    X_synth: np.ndarray,
    n_samples: int = 500,
) -> float:
    """
    Train an SVM to distinguish real from synthetic.
    Lower accuracy → more realistic synthesis.
    Both arrays: (N, D) mean features.
    """
    n = min(len(X_real), len(X_synth), n_samples)
    idx_r = np.random.choice(len(X_real),  n, replace=False)
    idx_s = np.random.choice(len(X_synth), n, replace=False)

    X = np.concatenate([X_real[idx_r], X_synth[idx_s]])
    y = np.array([0] * n + [1] * n)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Simple linear SVM
    clf = SVC(kernel="linear", C=1.0)
    clf.fit(X, y)
    return float(clf.score(X, y))


def window_features(windows: np.ndarray) -> np.ndarray:
    """
    Extract simple summary features from (N, D, T) windows
    for MMD / real-vs-synth evaluation.
    Returns (N, 2D): mean and std per channel.
    """
    return np.concatenate([
        windows.mean(axis=2),
        windows.std(axis=2),
    ], axis=1)
