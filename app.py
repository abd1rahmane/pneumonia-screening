"""Gradio demo: PneumoniaMNIST research classifier (not a medical device)."""
import gradio as gr
import numpy as np
from PIL import Image

from src.infer import load_checkpoint, predict_image

MODEL, CKPT = load_checkpoint("results/model.pt")


def classify(image):
    if image is None:
        return {"error": "Upload a chest X-ray image."}
    score = predict_image(MODEL, CKPT, image)
    thr = float(CKPT["threshold_sens90"])
    return {
        "pneumonia_probability": round(score, 4),
        "decision": "pneumonia" if score >= thr else "normal",
        "threshold": round(thr, 4),
        "note": "Research demo on 28x28 pediatric chest X-rays from PneumoniaMNIST. Not a medical device; do not use for clinical decisions.",
    }


demo = gr.Interface(
    fn=classify,
    inputs=gr.Image(type="pil", image_mode="L", label="Chest X-ray"),
    outputs=gr.JSON(label="Output"),
    title="Pneumonia screening — research demo",
    description="Small CNN trained on PneumoniaMNIST (MedMNIST). Threshold fixed at the validation operating point targeting 90% sensitivity. Research use only.",
)

if __name__ == "__main__":
    demo.launch()
