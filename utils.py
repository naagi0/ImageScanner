"""
utils.py — Shared helpers for Neural Vision Image Classifier.

Covers:
  • Image preprocessing & validation
  • Confidence tier logic
  • ImageNet label loading (with offline fallback)
  • Inference result dataclass
  • PIL ↔ base64 conversion helpers
  • Model metadata registry
"""

from __future__ import annotations

import io
import base64
import time
import urllib.request
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


# ─── Constants ────────────────────────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

IMAGENET_LABEL_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "data/imagenet_class_index.json"
)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB


# ─── Confidence tier system ───────────────────────────────────────────────────

@dataclass(frozen=True)
class ConfidenceTier:
    name:  str
    color: str   # hex
    low:   float # inclusive lower bound (0–1)
    high:  float # exclusive upper bound (0–1)


TIERS: list[ConfidenceTier] = [
    ConfidenceTier("High",  "#00d4ff", 0.50, 1.01),
    ConfidenceTier("Good",  "#10b981", 0.20, 0.50),
    ConfidenceTier("Low",   "#f59e0b", 0.05, 0.20),
    ConfidenceTier("Trace", "#7c3aed", 0.00, 0.05),
]


def get_tier(prob: float) -> ConfidenceTier:
    """Return the confidence tier for a given probability (0–1)."""
    for t in TIERS:
        if t.low <= prob < t.high:
            return t
    return TIERS[-1]


def tier_color(prob: float) -> str:
    return get_tier(prob).color


# ─── Model registry ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelSpec:
    name:         str
    params:       str
    depth:        str
    year:         int
    top1_acc:     float   # ImageNet top-1 accuracy (%)
    gradcam_layer: str    # attribute path for Grad-CAM target layer
    badge_class:  str     # CSS badge class used in the UI
    description:  str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "ResNet-50": ModelSpec(
        name          = "ResNet-50",
        params        = "25.5M",
        depth         = "50 layers",
        year          = 2015,
        top1_acc      = 76.1,
        gradcam_layer = "layer4",
        badge_class   = "badge-cyan",
        description   = "Classic residual network with skip connections. "
                        "Excellent balance of speed and accuracy.",
    ),
    "EfficientNet-B0": ModelSpec(
        name          = "EfficientNet-B0",
        params        = "5.3M",
        depth         = "~18 layers",
        year          = 2019,
        top1_acc      = 77.1,
        gradcam_layer = "features",
        badge_class   = "badge-violet",
        description   = "Compound-scaled CNN — smallest EfficientNet variant. "
                        "Highest accuracy-per-parameter in its class.",
    ),
    "VGG-16": ModelSpec(
        name          = "VGG-16",
        params        = "138M",
        depth         = "16 layers",
        year          = 2014,
        top1_acc      = 71.6,
        gradcam_layer = "features",
        badge_class   = "badge-amber",
        description   = "Deep sequential architecture. Large parameter count "
                        "but straightforward feature maps — great for Grad-CAM.",
    ),
}


# ─── Inference result ────────────────────────────────────────────────────────

@dataclass
class InferenceResult:
    indices:    np.ndarray        # shape (K,) int
    probs:      np.ndarray        # shape (K,) float32
    labels:     List[str]
    elapsed_ms: float
    model_name: str
    image_size: Tuple[int, int]   # (W, H) original PIL size

    @property
    def top_label(self) -> str:
        return self.labels[0] if self.labels else "unknown"

    @property
    def top_prob(self) -> float:
        return float(self.probs[0]) if len(self.probs) else 0.0

    @property
    def top_tier(self) -> ConfidenceTier:
        return get_tier(self.top_prob)

    def as_rows(self) -> List[dict]:
        return [
            {
                "rank":       i + 1,
                "label":      lbl,
                "prob":       float(p),
                "pct":        f"{p * 100:.4f}%",
                "tier":       get_tier(float(p)).name,
                "color":      get_tier(float(p)).color,
            }
            for i, (lbl, p) in enumerate(zip(self.labels, self.probs))
        ]


# ─── ImageNet labels ─────────────────────────────────────────────────────────

def load_imagenet_labels(timeout: int = 5) -> Dict[int, str]:
    """
    Load ImageNet class index from Google Storage.
    Falls back to generic 'class_N' names on network failure.
    """
    try:
        with urllib.request.urlopen(IMAGENET_LABEL_URL, timeout=timeout) as r:
            raw: dict = json.load(r)
        return {int(k): v[1].replace("_", " ") for k, v in raw.items()}
    except Exception:
        return {i: f"class_{i}" for i in range(1000)}


# ─── Preprocessing ────────────────────────────────────────────────────────────

_TRANSFORM = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def preprocess_image(img: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a normalised (1, 3, 224, 224) tensor."""
    return _TRANSFORM(img.convert("RGB")).unsqueeze(0)


def validate_image(img: Image.Image) -> Tuple[bool, str]:
    """
    Basic validation.  Returns (ok, error_message).
    """
    if img is None:
        return False, "No image provided."
    w, h = img.size
    if w < 16 or h < 16:
        return False, f"Image too small ({w}×{h}px). Minimum 16×16."
    if w > 10_000 or h > 10_000:
        return False, f"Image too large ({w}×{h}px). Maximum 10 000×10 000."
    return True, ""


# ─── Inference ────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    device: torch.device,
    labels_map: Dict[int, str],
    n: int = 10,
    model_name: str = "",
    original_size: Tuple[int, int] = (0, 0),
) -> InferenceResult:
    tensor = tensor.to(device)
    t0 = time.perf_counter()
    logits = model(tensor)
    elapsed = (time.perf_counter() - t0) * 1000

    probs = torch.softmax(logits, dim=-1)[0]
    topk  = torch.topk(probs, n)
    idxs  = topk.indices.cpu().numpy()
    vals  = topk.values.cpu().numpy()
    lbls  = [labels_map.get(int(i), f"class_{i}") for i in idxs]

    return InferenceResult(
        indices    = idxs,
        probs      = vals,
        labels     = lbls,
        elapsed_ms = elapsed,
        model_name = model_name,
        image_size = original_size,
    )


# ─── Image ↔ base64 helpers ───────────────────────────────────────────────────

def pil_to_b64(img: Image.Image, fmt: str = "JPEG") -> str:
    """Encode a PIL image to a base-64 string suitable for HTML src."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def b64_to_pil(b64: str) -> Image.Image:
    """Decode a base-64 string back to a PIL image."""
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data))


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert a (H, W, 3) uint8 numpy array to PIL."""
    return Image.fromarray(arr.astype(np.uint8))


# ─── Heatmap overlay helper ───────────────────────────────────────────────────

def build_heatmap_overlay(
    orig_img: Image.Image,
    cam: np.ndarray,
    alpha: float = 0.45,
    size: int = 224,
) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """
    Given an original image and a raw CAM array, return:
        (resized_original, heatmap_rgb, blended_overlay)
    All three at `size` × `size` pixels.
    """
    import cv2

    orig_np = np.array(orig_img.convert("RGB").resize((size, size)))

    cam_r   = cv2.resize(cam, (size, size))
    cam_n   = (cam_r - cam_r.min()) / (np.ptp(cam_r) + 1e-8)

    heat_bgr = cv2.applyColorMap(np.uint8(255 * cam_n), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    blended = np.clip(
        (1 - alpha) * orig_np + alpha * heat_rgb, 0, 255
    ).astype(np.uint8)

    return (
        Image.fromarray(orig_np),
        Image.fromarray(heat_rgb),
        Image.fromarray(blended),
    )


# ─── Misc ────────────────────────────────────────────────────────────────────

def format_ms(ms: float) -> str:
    """Pretty-format milliseconds: e.g. '23.4 ms' or '1.23 s'."""
    if ms >= 1000:
        return f"{ms / 1000:.2f} s"
    return f"{ms:.1f} ms"


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))
