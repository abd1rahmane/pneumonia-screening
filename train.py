"""Train SmallCNN on PneumoniaMNIST and select an operating threshold on validation."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.data import load_npz
from src.metrics import binary_metrics, select_threshold_for_sensitivity
from src.model import SmallCNN


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_model(model, loader, device):
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            scores.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            labels.extend(yb.numpy().tolist())
    return np.array(labels), np.array(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pneumoniamnist.npz")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    data = load_npz(args.data)
    xtr, ytr = data["train"]
    xval, yval = data["val"]
    mean, std = float(xtr.mean()), float(xtr.std())
    xtr_n, xval_n = (xtr - mean) / std, (xval - mean) / std

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(xtr_n).unsqueeze(1), torch.from_numpy(ytr).float()),
        batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(xval_n).unsqueeze(1), torch.from_numpy(yval).float()),
        batch_size=256, shuffle=False,
    )

    model = SmallCNN().to(device)
    pos_weight = torch.tensor([(ytr == 0).sum() / max(1, (ytr == 1).sum())], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_auc, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
        scheduler.step()
        yv, sv = evaluate_model(model, val_loader, device)
        val_auc = float(roc_auc_score(yv, sv))
        history.append({"epoch": epoch, "train_loss": total_loss / len(ytr), "val_auc": val_auc})
        print(f"epoch {epoch:02d} loss {total_loss / len(ytr):.4f} val_auc {val_auc:.4f}", flush=True)
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    yv, sv = evaluate_model(model, val_loader, device)
    threshold_90 = select_threshold_for_sensitivity(yv, sv, target=0.90)
    # Youden J on validation
    best_j, threshold_youden = -1.0, 0.5
    for t in np.unique(sv):
        m = binary_metrics(yv, sv, t)
        j = m["sensitivity_pneumonia"] + m["specificity_normal"] - 1
        if j > best_j:
            best_j, threshold_youden = j, float(t)

    torch.save({
        "state_dict": best_state,
        "mean": mean,
        "std": std,
        "threshold_50": 0.5,
        "threshold_youden": threshold_youden,
        "threshold_sens90": threshold_90,
        "val_auc": best_auc,
        "args": vars(args),
    }, out / "model.pt")
    (out / "training_history.json").write_text(json.dumps(history, indent=2))
    print("saved", out / "model.pt", "thresholds:", threshold_youden, threshold_90)


if __name__ == "__main__":
    main()
