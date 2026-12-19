"""Single-image inference for the Gradio demo and tests."""
import numpy as np
import torch
from PIL import Image

from .model import SmallCNN


def load_checkpoint(path="results/model.pt"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = SmallCNN()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def predict_image(model, ckpt, image):
    """image: PIL image or 28x28 numpy array in [0, 1]."""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("L").resize((28, 28)), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=2)
    x = (arr - ckpt["mean"]) / ckpt["std"]
    with torch.no_grad():
        score = float(torch.sigmoid(model(torch.from_numpy(x)[None, None])).item())
    return score
