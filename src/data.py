"""Load PneumoniaMNIST (MedMNIST v2/v3) from the official npz file."""
import numpy as np

URL = "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1"


def load_npz(path="data/pneumoniamnist.npz"):
    d = np.load(path)
    out = {}
    for split in ["train", "val", "test"]:
        x = d[f"{split}_images"].astype(np.float32) / 255.0
        y = d[f"{split}_labels"].ravel().astype(np.int64)
        out[split] = (x, y)
    return out


def normalize(x, mean, std):
    return (x - mean) / std
