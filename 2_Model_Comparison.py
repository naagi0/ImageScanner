"""
pages/2_🔬_Model_Comparison.py

Side-by-side comparison of all three models on the same uploaded image.
Runs inference with ResNet-50, EfficientNet-B0, and VGG-16 simultaneously
and renders a unified comparison dashboard.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


import time
import streamlit as st
import torch
import torchvision.models as models
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from PIL import Image

# local helpers
from utils import (
    load_imagenet_labels, preprocess_image, run_inference,
    build_heatmap_overlay, tier_color, MODEL_REGISTRY, format_ms,
)
from gradcam import GradCAM

st.set_page_config(
    page_title="Model Comparison · Neural Vision",
    page_icon="🔬",
    layout="wide",
)

# ─── Styles ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
  html,body,[class*="css"]{ font-family:'Inter',sans-serif; background:#0a0e1a!important; color:#f0f4ff; }
  [data-testid="stSidebar"]{ background:linear-gradient(180deg,#0d1321,#111827)!important; border-right:1px solid #1e2d45; }
  .section-title{ font-size:.82rem;font-weight:600;text-transform:uppercase;letter-spacing:1.5px;color:#00d4ff;
                  display:flex;align-items:center;gap:8px;margin:20px 0 12px; }
  .section-title::after{ content:'';flex:1;height:1px;background:#1e2d45; }
  .model-header{ background:linear-gradient(135deg,#111827,#1a2234);border:1px solid #1e2d45;
                 border-radius:10px;padding:14px 18px;margin-bottom:12px; }
  .metric-card{ background:#111827;border:1px solid #1e2d45;border-radius:10px;padding:14px 18px;text-align:center; }
  .mval{ font-family:'JetBrains Mono',monospace;font-size:1.4rem;font-weight:600;color:#00d4ff; }
  .mlbl{ font-size:.7rem;color:#8892a4;text-transform:uppercase;letter-spacing:1px;margin-top:3px; }
  .winner-badge{ background:rgba(0,212,255,.12);border:1px solid rgba(0,212,255,.3);color:#00d4ff;
                 font-size:.75rem;font-weight:600;padding:3px 10px;border-radius:99px; }
  #MainMenu,footer,header{ visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(135deg,#0d1321,#1a1040 50%,#0d2035);border:1px solid #1e2d45;
            border-radius:16px;padding:24px 32px;margin-bottom:24px;">
  <h1 style="font-size:1.5rem;font-weight:700;background:linear-gradient(90deg,#00d4ff,#7c3aed,#f59e0b);
              -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin:0 0 4px">
    🔬 Model Comparison
  </h1>
  <p style="color:#8892a4;font-size:.9rem;margin:0">
    Run ResNet-50, EfficientNet-B0, and VGG-16 on the same image simultaneously
  </p>
</div>
""", unsafe_allow_html=True)

# ─── Image upload ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📂 Upload Image for Comparison</div>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Upload an image to compare all three models",
    type=["jpg","jpeg","png","webp","bmp"],
    label_visibility="collapsed",
)

if not uploaded:
    st.info("Upload an image above to start a side-by-side model comparison.")
    st.stop()

img = Image.open(uploaded)
tensor = preprocess_image(img)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
labels_map = load_imagenet_labels()

# ─── Load all three models ────────────────────────────────────────────────────
@st.cache_resource
def load_all_models():
    d = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rn  = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1).to(d).eval()
    eff = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1).to(d).eval()
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).to(d).eval()
    return {"ResNet-50": rn, "EfficientNet-B0": eff, "VGG-16": vgg}, d

with st.spinner("Loading all models… (first run only)"):
    all_models, device = load_all_models()

# ─── Run inference on all ─────────────────────────────────────────────────────
results = {}
with st.spinner("Running inference on all 3 models…"):
    for name, m in all_models.items():
        results[name] = run_inference(
            m, tensor, device, labels_map, n=10,
            model_name=name, original_size=img.size,
        )

MODEL_COLORS = {"ResNet-50":"#00d4ff","EfficientNet-B0":"#7c3aed","VGG-16":"#f59e0b"}

# ─── KPI summary row ─────────────────────────────────────────────────────────
st.markdown('<div class="section-title">⚡ Head-to-Head Metrics</div>', unsafe_allow_html=True)
cols = st.columns(3, gap="medium")
fastest = min(results, key=lambda k: results[k].elapsed_ms)
highest = max(results, key=lambda k: results[k].top_prob)

for col, (name, res) in zip(cols, results.items()):
    spec  = MODEL_REGISTRY[name]
    color = MODEL_COLORS[name]
    tags  = []
    if name == fastest: tags.append("⚡ Fastest")
    if name == highest: tags.append("🎯 Most Confident")
    tag_html = " ".join(f'<span class="winner-badge">{t}</span>' for t in tags)
    with col:
        st.markdown(f"""
        <div class="model-header">
          <div style="font-size:.95rem;font-weight:700;color:{color};margin-bottom:6px">{name}</div>
          <div style="font-size:.78rem;color:#8892a4">{spec.params} params · Top-1 {spec.top1_acc}%</div>
          {f'<div style="margin-top:8px">{tag_html}</div>' if tag_html else ''}
        </div>
        """, unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        with m1:
            st.markdown(f'<div class="metric-card"><div class="mval" style="color:{color}">{res.elapsed_ms:.1f}</div><div class="mlbl">ms</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="mval" style="color:{color}">{res.top_prob*100:.1f}%</div><div class="mlbl">Top-1</div></div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:#111827;border:1px solid #1e2d45;border-radius:8px;padding:10px 14px;margin-top:8px">
          <div style="font-size:.7rem;color:#8892a4;text-transform:uppercase;letter-spacing:1px">Top Prediction</div>
          <div style="font-size:.92rem;font-weight:600;color:{color};margin-top:3px">{res.top_label}</div>
        </div>
        """, unsafe_allow_html=True)

# ─── Side-by-side top-5 predictions ──────────────────────────────────────────
st.markdown('<div class="section-title">🏆 Top-5 Predictions Side-by-Side</div>', unsafe_allow_html=True)
cols2 = st.columns(3, gap="medium")
for col, (name, res) in zip(cols2, results.items()):
    color = MODEL_COLORS[name]
    with col:
        st.markdown(f'<div style="font-size:.8rem;font-weight:600;color:{color};margin-bottom:8px">{name}</div>', unsafe_allow_html=True)
        for i, (lbl, prob) in enumerate(zip(res.labels[:5], res.probs[:5])):
            pct  = prob * 100
            w    = max(3, int(pct * 1.1))
            tc   = tier_color(float(prob))
            rank_style = f"color:{color};font-weight:700" if i == 0 else "color:#8892a4"
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:8px;padding:7px 10px;
                        background:#1a2234;border:1px solid #1e2d45;border-radius:6px;margin-bottom:5px">
              <span style="font-size:.75rem;{rank_style};min-width:18px">#{i+1}</span>
              <span style="flex:1;font-size:.82rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="{lbl}">{lbl}</span>
              <span style="font-family:monospace;font-size:.78rem;color:{tc}">{pct:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)

# ─── Agreement / disagreement analysis ────────────────────────────────────────
st.markdown('<div class="section-title">🤝 Model Agreement Analysis</div>', unsafe_allow_html=True)

all_top_labels = {name: set(res.labels[:5]) for name, res in results.items()}
names = list(results.keys())
n0, n1, n2 = names[0], names[1], names[2]

agree_all   = all_top_labels[n0] & all_top_labels[n1] & all_top_labels[n2]
agree_01    = (all_top_labels[n0] & all_top_labels[n1]) - agree_all
agree_02    = (all_top_labels[n0] & all_top_labels[n2]) - agree_all
agree_12    = (all_top_labels[n1] & all_top_labels[n2]) - agree_all

ca, cb, cc, cd = st.columns(4)
for col, lbl, items, color in [
    (ca, "All 3 Agree",   agree_all,  "#00d4ff"),
    (cb, f"{n0}+{n1[:3]}",  agree_01,   "#10b981"),
    (cc, f"{n0}+{n2[:3]}",  agree_02,   "#f59e0b"),
    (cd, f"{n1[:3]}+{n2[:3]}", agree_12, "#7c3aed"),
]:
    with col:
        st.markdown(f"""
        <div style="background:#111827;border:1px solid #1e2d45;border-radius:10px;padding:14px">
          <div style="font-size:.7rem;text-transform:uppercase;letter-spacing:1px;color:{color};margin-bottom:6px">{lbl}</div>
          <div style="font-size:1.4rem;font-weight:700;color:{color}">{len(items)}</div>
          <div style="font-size:.72rem;color:#8892a4;margin-top:6px">{'<br>'.join(list(items)[:3]) or 'None'}</div>
        </div>
        """, unsafe_allow_html=True)

# ─── Radar / spider chart ─────────────────────────────────────────────────────
st.markdown('<div class="section-title">🕸 Confidence Radar — Top-5</div>', unsafe_allow_html=True)

# Pick union of top-5 across all models for radar axes
union_labels = []
seen = set()
for res in results.values():
    for lbl in res.labels[:5]:
        if lbl not in seen:
            union_labels.append(lbl)
            seen.add(lbl)
union_labels = union_labels[:8]  # cap at 8 spokes

fig_radar = go.Figure()
for name, res in results.items():
    label_prob = dict(zip(res.labels, res.probs))
    vals = [label_prob.get(lbl, 0.0) * 100 for lbl in union_labels]
    vals += [vals[0]]  # close polygon
    fig_radar.add_trace(go.Scatterpolar(
        r    = vals,
        theta= union_labels + [union_labels[0]],
        fill = "toself",
        name = name,
        line = dict(color=MODEL_COLORS[name], width=2),
        fillcolor = MODEL_COLORS[name].replace("#","").ljust(6,"0"),
        opacity   = 0.25,
    ))
# Replace fillcolor with rgba
for i, name in enumerate(results.keys()):
    col = MODEL_COLORS[name]
    r,g,b = int(col[1:3],16),int(col[3:5],16),int(col[5:7],16)
    fig_radar.data[i].fillcolor = f"rgba({r},{g},{b},0.15)"

fig_radar.update_layout(
    polar=dict(
        bgcolor="#0a0e1a",
        radialaxis=dict(visible=True, range=[0,100], gridcolor="#1e2d45",
                        tickfont=dict(color="#8892a4", size=9), ticksuffix="%"),
        angularaxis=dict(gridcolor="#1e2d45", tickfont=dict(color="#8892a4", size=9)),
    ),
    paper_bgcolor="#111827", height=380,
    margin=dict(l=60,r=60,t=30,b=30),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#8892a4",size=11)),
    showlegend=True,
)
st.plotly_chart(fig_radar, use_container_width=True, config={"displayModeBar": False})

# ─── Speed benchmark bar ──────────────────────────────────────────────────────
st.markdown('<div class="section-title">⚡ Inference Speed Benchmark</div>', unsafe_allow_html=True)
bench_names = list(results.keys())
bench_times = [results[n].elapsed_ms for n in bench_names]
bench_colors= [MODEL_COLORS[n] for n in bench_names]

fig_bench = go.Figure(go.Bar(
    x=bench_names, y=bench_times,
    marker_color=bench_colors,
    marker_line_color="#0a0e1a", marker_line_width=1.5,
    text=[f"{t:.1f} ms" for t in bench_times],
    textposition="outside", textfont=dict(color="#f0f4ff", size=11),
    hovertemplate="<b>%{x}</b><br>%{y:.1f} ms<extra></extra>",
))
fig_bench.update_layout(
    paper_bgcolor="#111827", plot_bgcolor="#111827", height=260,
    margin=dict(l=40, r=20, t=10, b=40),
    yaxis=dict(title="Inference (ms)", gridcolor="#1e2d45", color="#8892a4",
               tickfont=dict(color="#8892a4")),
    xaxis=dict(color="#8892a4", tickfont=dict(color="#f0f4ff",size=12)),
)
st.plotly_chart(fig_bench, use_container_width=True, config={"displayModeBar": False})

# ─── Source image reminder ────────────────────────────────────────────────────
with st.expander("🖼 View Source Image"):
    st.image(img, width=300, caption=f"{img.width}×{img.height}px · {uploaded.type}")
