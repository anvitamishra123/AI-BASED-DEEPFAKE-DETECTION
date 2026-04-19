"""
Prediction Logic for DeepFake Detection
Loads model weights and runs inference on a single image.
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
from model.cnn_model import build_model

# ── Constants ──────────────────────────────────────────────────────────────────
CLASS_NAMES  = ["REAL", "FAKE"]
MODEL_PATH   = "model/deepfake_model.pth"
IMAGE_SIZE   = 224
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Image Preprocessing ────────────────────────────────────────────────────────
def get_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],   # ImageNet mean
            std =[0.229, 0.224, 0.225],   # ImageNet std
        ),
    ])


# ── Model Loader ───────────────────────────────────────────────────────────────
_model_cache = None   # global cache so model loads only once per process

def load_model():
    global _model_cache
    if _model_cache is not None:
        return _model_cache

    model = build_model(pretrained=True)   # ImageNet pretrained backbone

    if os.path.exists(MODEL_PATH):
        print(f"[INFO] Loading fine-tuned weights from {MODEL_PATH}")
        state = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state)
    else:
        print("[WARN] No fine-tuned weights found – using ImageNet pretrained backbone.")
        print(f"[INFO] Run train.py first to create {MODEL_PATH}")

    model.to(DEVICE)
    model.eval()
    _model_cache = model
    return model


# ── Single Image Prediction ────────────────────────────────────────────────────
def predict_image(image_path: str):
    """
    Run deepfake detection on an image file.

    Args:
        image_path: Path to image file.

    Returns:
        dict with keys: label, confidence, probabilities
    """
    model     = load_model()
    transform = get_transform()

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)   # (1, 3, 224, 224)

    with torch.no_grad():
        logits = model(tensor)                          # (1, 2)
        probs  = F.softmax(logits, dim=1)[0]            # (2,)

    real_prob = probs[0].item()
    fake_prob = probs[1].item()
    pred_idx  = torch.argmax(probs).item()
    label     = CLASS_NAMES[pred_idx]
    confidence= probs[pred_idx].item() * 100

    return {
        "label"        : label,
        "confidence"   : round(confidence, 2),
        "probabilities": {
            "REAL": round(real_prob * 100, 2),
            "FAKE": round(fake_prob * 100, 2),
        },
        "device_used"  : str(DEVICE),
    }
