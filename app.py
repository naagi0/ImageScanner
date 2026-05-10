"""
app.py — Neural Vision · Main Image Classifier page.

All shared logic (model registry, preprocessing, inference, tiers, Grad-CAM
overlay) lives in utils.py.  This file owns only UI and Streamlit wiring.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
import torchvision.models as models
try:
    import pandas as pd
except ImportError:
    pd = None
from datetime import datetime
from PIL import Image

from gradcam import GradCAM
from utils import (
    MODEL_REGISTRY,
    build_heatmap_overlay,
    load_imagenet_labels,
    preprocess_image,
    run_inference,
    tier_color,
    validate_image,
    format_ms,
)

# ─── Page config  (must be first Streamlit call) ─────────────────────────────
st.set_page_config(
    page_title="Neural Vision · Image Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Session state bootstrap ─────────────────────────────────────────────────
if "inference_history" not in st.session_state:
    st.session_state["inference_history"] = []
if "run_count" not in st.session_state:
    st.session_state["run_count"] = 0

# ─── Global CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

  :root {
    --bg-deep:      #0a0e1a;
    --bg-card:      #111827;
    --bg-muted:     #1a2234;
    --accent-cyan:  #00d4ff;
    --accent-violet:#7c3aed;
    --accent-amber: #f59e0b;
    --text-primary: #f0f4ff;
    --text-muted:   #8892a4;
    --border:       #1e2d45;
    --success:      #10b981;
  }

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--bg-deep) !important;
    color: var(--text-primary);
  }

  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1321 0%, #111827 100%) !important;
    border-right: 1px solid var(--border);
  }
  [data-testid="stSidebar"] p,
  [data-testid="stSidebar"] h1,
  [data-testid="stSidebar"] h2,
  [data-testid="stSidebar"] h3,
  [data-testid="stSidebar"] .stSelectbox label { color: var(--text-primary) !important; }

  .hero-header {
    background: linear-gradient(135deg, #0d1321 0%, #1a1040 50%, #0d2035 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
  }
  .hero-header::before {
    content: '';
    position: absolute;
    inset: 0;
    background:
      radial-gradient(ellipse at 70% 50%, rgba(0,212,255,.08) 0%, transparent 70%),
      radial-gradient(ellipse at 30% 20%, rgba(124,58,237,.07) 0%, transparent 60%);
    pointer-events: none;
  }
  .hero-title {
    font-size: 2rem; font-weight: 700; letter-spacing: -.5px;
    background: linear-gradient(90deg, #00d4ff, #7c3aed, #f59e0b);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin: 0 0 6px;
  }
  .hero-sub { color: var(--text-muted); font-size: .95rem; font-weight: 300; margin: 0; }

  .metric-card { background: var(--bg-card); border: 1px solid var(--border);
                 border-radius: 12px; padding: 20px 24px; text-align: center; }
  .metric-val  { font-family: 'JetBrains Mono', monospace; font-size: 1.6rem;
                 font-weight: 600; color: var(--accent-cyan); }
  .metric-lbl  { font-size: .75rem; color: var(--text-muted);
                 text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }

  .section-title {
    font-size: .85rem; font-weight: 600; text-transform: uppercase;
    letter-spacing: 1.5px; color: var(--accent-cyan);
    margin: 24px 0 12px; display: flex; align-items: center; gap: 8px;
  }
  .section-title::after { content: ''; flex: 1; height: 1px; background: var(--border); }

  [data-testid="stFileUploader"] {
    background: var(--bg-card) !important;
    border: 2px dashed var(--border) !important;
    border-radius: 12px !important;
    transition: border-color .2s;
  }
  [data-testid="stFileUploader"]:hover { border-color: var(--accent-cyan) !important; }

  .pred-row {
    display: flex; align-items: center; gap: 10px;
    margin-bottom: 8px; background: var(--bg-muted);
    border-radius: 8px; padding: 10px 14px; border: 1px solid var(--border);
  }
  .pred-rank { font-family: 'JetBrains Mono', monospace; font-size: .7rem;
               color: var(--text-muted); min-width: 24px; }
  .pred-name { flex: 1; font-size: .88rem; color: var(--text-primary);
               white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .pred-bar-bg { width: 120px; height: 6px; background: var(--bg-deep);
                 border-radius: 99px; overflow: hidden; }
  .pred-bar-fg { height: 100%; border-radius: 99px; transition: width .4s ease; }
  .pred-pct   { font-family: 'JetBrains Mono', monospace; font-size: .8rem;
                min-width: 48px; text-align: right; }
  .c-top1  { color: var(--accent-cyan)   !important; }
  .c-top3  { color: var(--success)       !important; }
  .c-rest  { color: var(--text-muted)    !important; }

  .badge { display: inline-flex; align-items: center; gap: 5px; font-size: .72rem;
           font-weight: 600; padding: 3px 10px; border-radius: 99px;
           text-transform: uppercase; letter-spacing: .8px; }
  .badge-cyan   { background: rgba(0,212,255,.1);  color: var(--accent-cyan);
                  border: 1px solid rgba(0,212,255,.25); }
  .badge-violet { background: rgba(124,58,237,.1); color: #a78bfa;
                  border: 1px solid rgba(124,58,237,.25); }
  .badge-amber  { background: rgba(245,158,11,.1); color: var(--accent-amber);
                  border: 1px solid rgba(245,158,11,.25); }

  .plot-wrap { background: var(--bg-card); border: 1px solid var(--border);
               border-radius: 12px; padding: 8px; overflow: hidden; }
  .model-card { background: var(--bg-muted); border: 1px solid var(--border);
                border-radius: 10px; padding: 14px 16px; margin-top: 8px;
                font-size: .82rem; color: var(--text-muted); line-height: 1.6; }
  .model-card strong { color: var(--text-primary); }
  .tier-dot { display: inline-block; width: 10px; height: 10px;
              border-radius: 50%; margin-right: 4px; }
  .stButton > button {
    background: linear-gradient(135deg, var(--accent-violet), #4f46e5) !important;
    color: white !important; border: none !important; border-radius: 8px !important;
    font-weight: 600 !important; letter-spacing: .3px !important;
    padding: 8px 20px !important; transition: opacity .2s !important; width: 100%;
  }
  .stButton > button:hover { opacity: .85 !important; }
  #MainMenu, footer, header { visibility: hidden; }
  .stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(name: str) -> tuple[torch.nn.Module, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "ResNet-50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    elif name == "EfficientNet-B0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    else:
        m = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    return m.to(device).eval(), device


@st.cache_data
def cached_labels() -> dict:
    return load_imagenet_labels()


def _metric(val: str, lbl: str, mt: str = "0") -> str:
    return (f'<div class="metric-card" style="margin-top:{mt};">'
            f'<div class="metric-val">{val}</div>'
            f'<div class="metric-lbl">{lbl}</div></div>')


def build_3d_chart(labels: list[str], probs: np.ndarray) -> go.Figure:
    colors = [tier_color(float(p)) for p in probs]
    short  = [l[:22] + "…" if len(l) > 22 else l for l in labels]
    x      = list(range(len(short)))
    fig    = go.Figure()
    for xi, prob, color, lbl in zip(x, probs, colors, labels):
        fig.add_trace(go.Scatter3d(
            x=[xi, xi, xi+0.7, xi+0.7, xi], y=[0]*5, z=[0, prob, prob, 0, 0],
            mode="lines", line=dict(color=color, width=6),
            showlegend=False, hoverinfo="skip",
        ))
        fig.add_trace(go.Mesh3d(
            x=[xi, xi, xi+0.7, xi+0.7], y=[0]*4, z=[0, prob, prob, 0],
            i=[0, 0], j=[1, 2], k=[2, 3], color=color, opacity=0.72,
            showlegend=False,
            hovertext=f"<b>{lbl}</b><br>{prob*100:.2f}%", hoverinfo="text",
        ))
    fig.update_layout(
        scene=dict(
            xaxis=dict(tickvals=x, ticktext=short,
                       tickfont=dict(size=9, color="#8892a4"),
                       gridcolor="#1e2d45", backgroundcolor="#0a0e1a",
                       showbackground=True, title=""),
            yaxis=dict(visible=False, showgrid=False,
                       backgroundcolor="#0a0e1a", showbackground=True),
            zaxis=dict(title="Confidence", tickformat=".0%",
                       gridcolor="#1e2d45", backgroundcolor="#0a0e1a",
                       showbackground=True,
                       tickfont=dict(size=9, color="#8892a4"),
                       titlefont=dict(color="#8892a4")),
            camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9)),
            bgcolor="#0a0e1a",
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        paper_bgcolor="#111827", plot_bgcolor="#111827", height=420,
        title=dict(text="Top-10 Predictions · 3-D Confidence View",
                   font=dict(size=12, color="#8892a4"), x=0.5, y=0.97),
    )
    return fig


def render_predictions_html(labels: list[str], probs: np.ndarray) -> str:
    html = ""
    for i, (lbl, prob) in enumerate(zip(labels, probs)):
        pct   = prob * 100
        color = tier_color(float(prob))
        css   = "c-top1" if i == 0 else ("c-top3" if i < 3 else "c-rest")
        bar_w = max(2, int(pct * 1.2))
        html += (
            f'<div class="pred-row">'
            f'<span class="pred-rank">#{i+1}</span>'
            f'<span class="pred-name {css}" title="{lbl}">{lbl}</span>'
            f'<div class="pred-bar-bg">'
            f'<div class="pred-bar-fg" style="width:{bar_w}px;background:{color}"></div>'
            f'</div>'
            f'<span class="pred-pct {css}">{pct:.1f}%</span>'
            f'</div>'
        )
    return html


def run_gradcam(model, tensor, device, class_idx, model_name) -> np.ndarray | None:
    try:
        gc  = GradCAM(model, model_name)
        cam = gc.generate(tensor.to(device), class_idx)
        gc.remove_hooks()
        return cam
    except Exception:
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:20px;">
      <div style="font-size:1.8rem;">🧠</div>
      <div>
        <div style="font-weight:700;font-size:1rem;color:#f0f4ff;">Neural Vision</div>
        <div style="font-size:.72rem;color:#8892a4;letter-spacing:.5px;">Image Classifier v2.0</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Model Selection</div>', unsafe_allow_html=True)
    model_name: str = st.selectbox(
        "Architecture", options=list(MODEL_REGISTRY.keys()),
        index=0, label_visibility="collapsed",
    )
    spec = MODEL_REGISTRY[model_name]
    st.markdown(f"""
    <div class="model-card">
      <span class="badge {spec.badge_class}">{model_name}</span><br><br>
      <strong>Parameters:</strong> {spec.params}<br>
      <strong>Depth:</strong> {spec.depth}<br>
      <strong>Year:</strong> {spec.year}<br>
      <strong>Top-1 Acc:</strong> {spec.top1_acc}%
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title" style="margin-top:28px;">Inference Stats</div>',
                unsafe_allow_html=True)
    timer_slot  = st.empty()
    device_slot = st.empty()
    runs_slot   = st.empty()

    st.markdown('<div class="section-title" style="margin-top:28px;">Confidence Tiers</div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:.8rem;color:#8892a4;line-height:2.2;">
      <span class="tier-dot" style="background:#00d4ff;"></span>
      <b style="color:#f0f4ff">High</b> &ge; 50%<br>
      <span class="tier-dot" style="background:#10b981;"></span>
      <b style="color:#f0f4ff">Good</b> 20&ndash;50%<br>
      <span class="tier-dot" style="background:#f59e0b;"></span>
      <b style="color:#f0f4ff">Low</b> 5&ndash;20%<br>
      <span class="tier-dot" style="background:#7c3aed;"></span>
      <b style="color:#f0f4ff">Trace</b> &lt; 5%
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title" style="margin-top:28px;">Settings</div>',
                unsafe_allow_html=True)
    top_k        = st.slider("Predictions to show", 3, 10, 10)
    show_gradcam = st.toggle("Show Grad-CAM heatmap", value=True)

    st.markdown("---")
    st.markdown(
        '<div style="font-size:.7rem;color:#4a5568;text-align:center;">'
        'Powered by PyTorch · ResNet · EfficientNet · VGG</div>',
        unsafe_allow_html=True,
    )

# Sidebar placeholders — initial values
timer_slot.markdown(_metric("—", "Inference (ms)"),                     unsafe_allow_html=True)
device_slot.markdown(_metric("—", "Device", "8px"),                     unsafe_allow_html=True)
runs_slot.markdown(_metric(str(st.session_state["run_count"]),
                            "Session Runs", "8px"),                      unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-header">
  <h1 class="hero-title">Neural Vision &middot; Image Classifier</h1>
  <p class="hero-sub">
    Deep learning image recognition &middot; PyTorch pre-trained models
    &middot; Grad-CAM explainability
  </p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-title">📂 Upload Image</div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Drag & drop an image here, or click to browse",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    help="Supports JPG, PNG, WebP, BMP · Max 200 MB",
)

if uploaded is None:
    st.markdown("""
    <div style="background:#111827;border:1px dashed #1e2d45;border-radius:12px;
                padding:48px;text-align:center;margin-top:8px;">
      <div style="font-size:2.8rem;margin-bottom:14px;">🖼️</div>
      <div style="color:#8892a4;font-size:.95rem;">Upload an image to begin inference</div>
      <div style="color:#4a5568;font-size:.8rem;margin-top:6px;">
        Any object, animal, food, landmark — try it all!
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─── Load + validate ──────────────────────────────────────────────────────────
img = Image.open(uploaded)
ok, err = validate_image(img)
if not ok:
    st.error(f"Invalid image: {err}")
    st.stop()

# ─── Model ────────────────────────────────────────────────────────────────────
with st.spinner(f"Loading {model_name}…"):
    model, device = load_model(model_name)

device_slot.markdown(_metric("CUDA 🚀" if device.type == "cuda" else "CPU 🧊",
                              "Device", "8px"), unsafe_allow_html=True)

# ─── Inference ────────────────────────────────────────────────────────────────
tensor = preprocess_image(img)
with st.spinner("Running inference…"):
    result = run_inference(
        model, tensor, device, cached_labels(),
        n=top_k, model_name=model_name, original_size=img.size,
    )

timer_slot.markdown(_metric(f"{result.elapsed_ms:.1f}", "Inference (ms)"),
                    unsafe_allow_html=True)

# ─── Session history ──────────────────────────────────────────────────────────
st.session_state["run_count"] += 1
st.session_state["inference_history"].append({
    "timestamp":  datetime.now().isoformat(),
    "model_name": result.model_name,
    "top_label":  result.top_label,
    "top_prob":   result.top_prob,
    "elapsed_ms": result.elapsed_ms,
    "image_name": uploaded.name,
    "image_w":    img.width,
    "image_h":    img.height,
})
runs_slot.markdown(_metric(str(st.session_state["run_count"]),
                            "Session Runs", "8px"), unsafe_allow_html=True)


# ─── Image + predictions ──────────────────────────────────────────────────────
col_img, col_pred = st.columns([1, 1.3], gap="large")

with col_img:
    st.markdown('<div class="section-title">🖼️ Input Image</div>', unsafe_allow_html=True)
    st.image(img, use_container_width=True,
             caption=f"{img.width}×{img.height}px · {uploaded.type}")
    tier = result.top_tier
    st.markdown(f"""
    <div style="margin-top:12px;background:#111827;border:1px solid #1e2d45;
                border-radius:10px;padding:14px 18px;">
      <div style="font-size:.7rem;text-transform:uppercase;letter-spacing:1px;
                  color:#8892a4;margin-bottom:4px;">Top Prediction</div>
      <div style="font-size:1.05rem;font-weight:600;color:{tier.color};">{result.top_label}</div>
      <div style="font-size:.85rem;color:#f59e0b;font-family:'JetBrains Mono',monospace;">
        {result.top_prob*100:.2f}% &middot; {tier.name} confidence
      </div>
    </div>
    """, unsafe_allow_html=True)

with col_pred:
    st.markdown('<div class="section-title">🏆 Top Predictions</div>', unsafe_allow_html=True)
    st.markdown(render_predictions_html(result.labels, result.probs), unsafe_allow_html=True)


# ─── Grad-CAM ─────────────────────────────────────────────────────────────────
if show_gradcam:
    st.markdown('<div class="section-title">🔬 Grad-CAM Explainability</div>',
                unsafe_allow_html=True)
    with st.spinner("Generating Grad-CAM heatmap…"):
        cam = run_gradcam(model, tensor, device, int(result.indices[0]), model_name)

    if cam is not None:
        orig_pil, heat_pil, blend_pil = build_heatmap_overlay(img, cam)
        c1, c2, c3 = st.columns(3)
        c1.image(orig_pil,  caption="Original (224×224)",               use_container_width=True)
        c2.image(heat_pil,  caption="Grad-CAM Heatmap",                 use_container_width=True)
        c3.image(blend_pil, caption=f"Overlay — focused on: {result.top_label}",
                 use_container_width=True)
        st.markdown("""
        <div style="background:#111827;border:1px solid #1e2d45;border-radius:8px;
                    padding:10px 16px;font-size:.78rem;color:#8892a4;">
          🔴 <b style="color:#f0f4ff">Hot regions</b> (red/yellow) = high model attention &middot;
          🔵 <b style="color:#f0f4ff">Cool regions</b> (blue) = low attention &middot;
          Grad-CAM highlights &#x2202;score/&#x2202;A gradients at the final conv layer.
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("Grad-CAM could not be generated for this model/image combination.")


# ─── 3-D chart ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📊 3-D Confidence Chart</div>', unsafe_allow_html=True)
st.markdown('<div class="plot-wrap">', unsafe_allow_html=True)
st.plotly_chart(build_3d_chart(result.labels, result.probs),
                use_container_width=True, config={"displayModeBar": False})
st.markdown("</div>", unsafe_allow_html=True)


# ─── Raw table ────────────────────────────────────────────────────────────────
with st.expander("📋 Raw Probability Table", expanded=False):
    df = pd.DataFrame([{
        "Rank":        f"#{r['rank']}",
        "Class":       r["label"],
        "Probability": r["pct"],
        "Tier":        r["tier"],
    } for r in result.as_rows()])
    st.dataframe(df, use_container_width=True, hide_index=True)
