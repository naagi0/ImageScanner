"""
pages/1_📊_Analytics.py

Session analytics dashboard — tracks every inference run within the session,
shows history, comparison charts, and aggregate statistics.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime

st.set_page_config(
    page_title="Analytics · Neural Vision",
    page_icon="📊",
    layout="wide",
)

# ─── Shared CSS (same dark theme) ────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
  html, body, [class*="css"] { font-family:'Inter',sans-serif; background:#0a0e1a!important; color:#f0f4ff; }
  [data-testid="stSidebar"] { background:linear-gradient(180deg,#0d1321,#111827)!important; border-right:1px solid #1e2d45; }
  .metric-card { background:#111827; border:1px solid #1e2d45; border-radius:12px; padding:20px 24px; text-align:center; }
  .metric-val  { font-family:'JetBrains Mono',monospace; font-size:1.8rem; font-weight:600; color:#00d4ff; }
  .metric-lbl  { font-size:.72rem; color:#8892a4; text-transform:uppercase; letter-spacing:1px; margin-top:4px; }
  .section-title { font-size:.82rem; font-weight:600; text-transform:uppercase; letter-spacing:1.5px; color:#00d4ff;
                   display:flex; align-items:center; gap:8px; margin:20px 0 12px; }
  .section-title::after { content:''; flex:1; height:1px; background:#1e2d45; }
  #MainMenu, footer, header { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(135deg,#0d1321,#1a1040 50%,#0d2035);border:1px solid #1e2d45;
            border-radius:16px;padding:24px 32px;margin-bottom:24px;">
  <h1 style="font-size:1.5rem;font-weight:700;background:linear-gradient(90deg,#00d4ff,#7c3aed,#f59e0b);
              -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin:0 0 4px">
    📊 Session Analytics
  </h1>
  <p style="color:#8892a4;font-size:.9rem;margin:0">Inference history, confidence trends, and model comparison</p>
</div>
""", unsafe_allow_html=True)

# ─── Session history ──────────────────────────────────────────────────────────
history: list = st.session_state.get("inference_history", [])

if not history:
    st.markdown("""
    <div style="background:#111827;border:1px dashed #1e2d45;border-radius:12px;padding:60px;text-align:center">
      <div style="font-size:3rem;margin-bottom:16px">📭</div>
      <div style="color:#8892a4;font-size:.95rem">No inference runs recorded yet.</div>
      <div style="color:#4a5568;font-size:.8rem;margin-top:6px">
        Upload and classify images on the main page — each run is automatically logged here.
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ─── Build DataFrame ──────────────────────────────────────────────────────────
df = pd.DataFrame(history)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["run"]       = range(1, len(df) + 1)

# ─── KPI row ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📈 Session Summary</div>', unsafe_allow_html=True)
k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    st.markdown(f'<div class="metric-card"><div class="metric-val">{len(df)}</div><div class="metric-lbl">Total Runs</div></div>', unsafe_allow_html=True)
with k2:
    avg_ms = df["elapsed_ms"].mean()
    st.markdown(f'<div class="metric-card"><div class="metric-val">{avg_ms:.1f}</div><div class="metric-lbl">Avg ms</div></div>', unsafe_allow_html=True)
with k3:
    best_ms = df["elapsed_ms"].min()
    st.markdown(f'<div class="metric-card"><div class="metric-val">{best_ms:.1f}</div><div class="metric-lbl">Best ms</div></div>', unsafe_allow_html=True)
with k4:
    avg_top1 = df["top_prob"].mean() * 100
    st.markdown(f'<div class="metric-card"><div class="metric-val">{avg_top1:.1f}%</div><div class="metric-lbl">Avg Top-1</div></div>', unsafe_allow_html=True)
with k5:
    models_used = df["model_name"].nunique()
    st.markdown(f'<div class="metric-card"><div class="metric-val">{models_used}</div><div class="metric-lbl">Models Used</div></div>', unsafe_allow_html=True)

# ─── Charts row ───────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">⚡ Inference Time Over Runs</div>', unsafe_allow_html=True)

PLOT_BG   = "#111827"
GRID_COL  = "#1e2d45"
TEXT_COL  = "#8892a4"
MODEL_COLORS = {"ResNet-50": "#00d4ff", "EfficientNet-B0": "#7c3aed", "VGG-16": "#f59e0b"}

fig_time = go.Figure()
for model, grp in df.groupby("model_name"):
    color = MODEL_COLORS.get(model, "#8892a4")
    fig_time.add_trace(go.Scatter(
        x=grp["run"], y=grp["elapsed_ms"],
        mode="lines+markers",
        name=model,
        line=dict(color=color, width=2),
        marker=dict(size=7, color=color, line=dict(color="#0a0e1a", width=1.5)),
        hovertemplate=f"<b>{model}</b><br>Run #%{{x}}<br>%{{y:.1f}} ms<extra></extra>",
    ))
fig_time.update_layout(
    paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG, height=260,
    margin=dict(l=50, r=20, t=20, b=40),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_COL, size=11)),
    xaxis=dict(title="Run #", gridcolor=GRID_COL, color=TEXT_COL, tickfont=dict(color=TEXT_COL)),
    yaxis=dict(title="Inference (ms)", gridcolor=GRID_COL, color=TEXT_COL, tickfont=dict(color=TEXT_COL)),
)
st.plotly_chart(fig_time, use_container_width=True, config={"displayModeBar": False})

# ─── Confidence + model distribution ─────────────────────────────────────────
col_a, col_b = st.columns(2, gap="large")

with col_a:
    st.markdown('<div class="section-title">🎯 Top-1 Confidence Distribution</div>', unsafe_allow_html=True)
    fig_hist = go.Figure(go.Histogram(
        x=df["top_prob"] * 100,
        nbinsx=20,
        marker_color="#00d4ff",
        marker_line_color="#0a0e1a",
        marker_line_width=1,
        opacity=0.85,
        hovertemplate="Confidence: %{x:.0f}%<br>Count: %{y}<extra></extra>",
    ))
    fig_hist.update_layout(
        paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG, height=260,
        margin=dict(l=50, r=20, t=10, b=40),
        xaxis=dict(title="Top-1 Confidence (%)", gridcolor=GRID_COL, color=TEXT_COL, tickfont=dict(color=TEXT_COL)),
        yaxis=dict(title="Count", gridcolor=GRID_COL, color=TEXT_COL, tickfont=dict(color=TEXT_COL)),
    )
    st.plotly_chart(fig_hist, use_container_width=True, config={"displayModeBar": False})

with col_b:
    st.markdown('<div class="section-title">🧠 Model Usage Breakdown</div>', unsafe_allow_html=True)
    model_counts = df["model_name"].value_counts().reset_index()
    model_counts.columns = ["model", "count"]
    fig_pie = go.Figure(go.Pie(
        labels=model_counts["model"],
        values=model_counts["count"],
        marker=dict(
            colors=[MODEL_COLORS.get(m, "#8892a4") for m in model_counts["model"]],
            line=dict(color="#0a0e1a", width=2),
        ),
        textfont=dict(color="#f0f4ff", size=11),
        hole=0.55,
        hovertemplate="<b>%{label}</b><br>%{value} runs (%{percent})<extra></extra>",
    ))
    fig_pie.add_annotation(
        text=f"{len(df)}<br><span style='font-size:10'>runs</span>",
        x=0.5, y=0.5, font_size=18, showarrow=False,
        font_color="#f0f4ff",
    )
    fig_pie.update_layout(
        paper_bgcolor=PLOT_BG, height=260,
        margin=dict(l=20, r=20, t=10, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_COL, size=11)),
        showlegend=True,
    )
    st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})

# ─── Confidence tier heatmap ──────────────────────────────────────────────────
st.markdown('<div class="section-title">🔥 Confidence × Model Scatter</div>', unsafe_allow_html=True)

fig_scatter = go.Figure()
for model, grp in df.groupby("model_name"):
    color = MODEL_COLORS.get(model, "#8892a4")
    fig_scatter.add_trace(go.Scatter(
        x=grp["run"],
        y=grp["top_prob"] * 100,
        mode="markers",
        name=model,
        marker=dict(
            size=grp["top_prob"] * 30 + 6,
            color=color,
            opacity=0.7,
            line=dict(color="#0a0e1a", width=1),
        ),
        text=grp["top_label"],
        hovertemplate=(
            "<b>%{text}</b><br>"
            f"Model: {model}<br>"
            "Confidence: %{y:.1f}%<br>"
            "Run #%{x}<extra></extra>"
        ),
    ))
# Tier lines
for thresh, label, color in [(50,"High","#00d4ff"),(20,"Good","#10b981"),(5,"Low","#f59e0b")]:
    fig_scatter.add_hline(y=thresh, line_dash="dot", line_color=color, opacity=0.4,
                          annotation_text=label, annotation_font_color=color,
                          annotation_font_size=9)
fig_scatter.update_layout(
    paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG, height=300,
    margin=dict(l=50, r=20, t=10, b=40),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_COL, size=11)),
    xaxis=dict(title="Run #", gridcolor=GRID_COL, color=TEXT_COL, tickfont=dict(color=TEXT_COL)),
    yaxis=dict(title="Top-1 Confidence (%)", gridcolor=GRID_COL, color=TEXT_COL,
               tickfont=dict(color=TEXT_COL), range=[0, 105]),
)
st.plotly_chart(fig_scatter, use_container_width=True, config={"displayModeBar": False})

# ─── History table ────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📋 Full Inference Log</div>', unsafe_allow_html=True)
display_df = df[["run","timestamp","model_name","top_label","top_prob","elapsed_ms"]].copy()
display_df["top_prob"]   = (display_df["top_prob"] * 100).round(2).astype(str) + "%"
display_df["elapsed_ms"] = display_df["elapsed_ms"].round(1).astype(str) + " ms"
display_df["timestamp"]  = display_df["timestamp"].dt.strftime("%H:%M:%S")
display_df.columns       = ["Run","Time","Model","Top Prediction","Confidence","Inference Time"]
st.dataframe(display_df, use_container_width=True, hide_index=True)

# ─── Export ───────────────────────────────────────────────────────────────────
col_exp1, col_exp2 = st.columns(2)
with col_exp1:
    csv = df.to_csv(index=False).encode()
    st.download_button("⬇ Download CSV", csv, "neural_vision_history.csv", "text/csv", use_container_width=True)
with col_exp2:
    if st.button("🗑 Clear Session History", use_container_width=True):
        st.session_state["inference_history"] = []
        st.rerun()
