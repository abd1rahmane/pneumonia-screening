# pneumonia-screening

Pneumonia classification on pediatric chest X-rays (PneumoniaMNIST), with threshold selection at a clinically motivated operating point and bootstrap confidence intervals.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
curl -L "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1" -o data/pneumoniamnist.npz
python train.py --epochs 20
python evaluate.py          # writes results/metrics.json, roc.png, confusion.png
python app.py               # Gradio demo
```

## Results (held-out test split, n = 624: 234 normal / 390 pneumonia)

Small CNN (~115k parameters) trained from scratch for 20 epochs on 4,708 images; checkpoint and operating thresholds selected on the 524-image validation split. No test images were used for training or threshold selection.

| Operating point | Threshold | Sensitivity (pneumonia) | Specificity (normal) | PPV | NPV | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Default 0.5 | 0.500 | 1.000 | 0.393 | 0.733 | 1.000 | 0.772 |
| Youden J (val) | 0.941 | 0.987 (95% CI 0.975–0.997) | 0.688 (0.630–0.747) | 0.841 | 0.970 | 0.875 |
| ≥90% sensitivity target (val) | 0.987 | 0.956 (0.935–0.975) | 0.825 (0.773–0.871) | 0.901 | 0.919 | 0.907 |

**AUROC: 0.956** (95% bootstrap CI 0.938–0.972). Validation AUROC was 0.998; the gap to test is a reminder that this single small split is not a generalisation guarantee.

The 0.5 threshold is badly calibrated (positive-class weighting pushes scores toward 1), which is why the operating point is selected on validation. At the ≥90%-sensitivity threshold the model catches 373/390 pneumonia cases while flagging 41/234 normal images; the confusion matrix is in `results/confusion.png` and the ROC curve in `results/roc.png`.

## Repo layout

```
src/data.py      load PneumoniaMNIST npz, normalize
src/model.py     SmallCNN (3 conv blocks + BN + global average pool)
src/metrics.py   sensitivity/specificity/PPV/NPV/F1, threshold selection, bootstrap CIs
src/infer.py     single-image inference
train.py         training + validation checkpoint/threshold selection
evaluate.py      test metrics, bootstrap CIs, ROC and confusion-matrix plots
app.py           Gradio research demo
tests/           numpy metric tests (no data or GPU required)
results/         model.pt, metrics.json, training_history.json, plots
```

## Data

PneumoniaMNIST from [MedMNIST](https://medmnist.com/) (CC BY 4.0), 28×28 grayscale pediatric chest X-rays derived from Kermany et al. (2018). Citation:

> Yang, J., Shi, R., Wei, D. et al. MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data* 10, 41 (2023).

## Limitations

- **Research demo only — not a medical device and not for clinical decisions.**
- 28×28 input, pediatric dataset, single train/val/test split; no external or site-shift validation.
- Thresholds are selected on the validation split; test intervals are bootstrap estimates on n=624 and are correspondingly wide.
- No calibration (e.g. Platt/isotonic) or subgroup analysis (age/sex/view) — both are next steps before any claim of deployment readiness.
- In a screening setting, false negatives cost more than false positives; the sensitivity-target threshold is the relevant operating point, not the 0.5 default.

## License

MIT (code). Dataset terms: CC BY 4.0 via MedMNIST.
