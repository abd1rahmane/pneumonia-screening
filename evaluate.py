"""Evaluate the saved checkpoint on the held-out PneumoniaMNIST test split."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

from src.data import load_npz
from src.metrics import binary_metrics, bootstrap_ci
from src.model import SmallCNN


def main():
    out = Path("results")
    ckpt = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = SmallCNN().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    xt, yt = load_npz("data/pneumoniamnist.npz")["test"]
    xt = (xt - ckpt["mean"]) / ckpt["std"]
    with torch.no_grad():
        scores = torch.sigmoid(model(torch.from_numpy(xt).unsqueeze(1).to(device))).cpu().numpy()

    auc = float(roc_auc_score(yt, scores))
    # 95% bootstrap CI for AUROC
    rng = np.random.default_rng(0)
    aucs = []
    for _ in range(1000):
        idx = rng.integers(0, len(yt), len(yt))
        if len(np.unique(yt[idx])) == 2:
            aucs.append(roc_auc_score(yt[idx], scores[idx]))
    auc_ci = [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]

    metrics = {
        "n_test": int(len(yt)),
        "class_balance": {"normal": int((yt == 0).sum()), "pneumonia": int((yt == 1).sum())},
        "auroc": auc,
        "auroc_95ci": auc_ci,
        "thresholds": {
            "0.5": binary_metrics(yt, scores, 0.5),
            "youden_val": binary_metrics(yt, scores, ckpt["threshold_youden"]),
            "sensitivity_90_val": binary_metrics(yt, scores, ckpt["threshold_sens90"]),
        },
    }
    # sensitivity CI at each operating point
    for name, t in [("youden_val", ckpt["threshold_youden"]), ("sensitivity_90_val", ckpt["threshold_sens90"])]:
        m = metrics["thresholds"][name]
        m["sensitivity_95ci"] = list(bootstrap_ci(yt, scores, t, lambda m: m["sensitivity_pneumonia"], seed=1))
        m["specificity_95ci"] = list(bootstrap_ci(yt, scores, t, lambda m: m["specificity_normal"], seed=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez(out / "test_predictions.npz", y_true=yt, y_score=scores)

    # Plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(yt, scores)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f} (95% CI {auc_ci[0]:.3f}-{auc_ci[1]:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("PneumoniaMNIST test ROC")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "roc.png", dpi=140)
    plt.close(fig)

    t = ckpt["threshold_sens90"]
    cm = confusion_matrix(yt, (scores >= t).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    ax.set_xticks([0, 1], ["normal", "pneumonia"])
    ax.set_yticks([0, 1], ["normal", "pneumonia"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix @ sensitivity-90 threshold ({t:.3f})")
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=140)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
