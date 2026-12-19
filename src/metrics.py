"""Binary clinical classification metrics (numpy only)."""
import numpy as np


def binary_metrics(y_true, y_score, threshold=0.5):
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score).ravel()
    y_pred = (y_score >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if precision + sensitivity else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity_pneumonia": sensitivity,
        "specificity_normal": specificity,
        "precision_ppv": precision,
        "npv": npv,
        "f1": f1,
        "accuracy": accuracy,
    }


def select_threshold_for_sensitivity(y_true, y_score, target=0.90):
    """Highest threshold on validation scores that still reaches target sensitivity."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score).ravel()
    candidates = np.unique(y_score)
    best = 1.0
    for t in candidates:
        m = binary_metrics(y_true, y_score, t)
        if m["sensitivity_pneumonia"] >= target:
            best = float(t)
    return best


def bootstrap_ci(y_true, y_score, threshold, metric, n=1000, seed=0):
    """Non-parametric 95% bootstrap interval for a metric function."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int).ravel()
    y_score = np.asarray(y_score).ravel()
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        m = binary_metrics(y_true[idx], y_score[idx], threshold)
        vals.append(metric(m))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
