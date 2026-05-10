"""
pages/3_📖_About.py

Documentation, architecture explainer, and usage guide.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


import streamlit as st

st.set_page_config(
    page_title="About · Neural Vision",
    page_icon="📖",
    layout="wide",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
  html,body,[class*="css"]{ font-family:'Inter',sans-serif; background:#0a0e1a!important; color:#f0f4ff; }
  [data-testid="stSidebar"]{ background:linear-gradient(180deg,#0d1321,#111827)!important; border-right:1px solid #1e2d45; }
  .section-title{ font-size:.82rem;font-weight:600;text-transform:uppercase;letter-spacing:1.5px;color:#00d4ff;
                  display:flex;align-items:center;gap:8px;margin:24px 0 14px; }
  .section-title::after{ content:'';flex:1;height:1px;background:#1e2d45; }
  .info-card{ background:#111827;border:1px solid #1e2d45;border-radius:12px;padding:20px 24px;margin-bottom:14px; }
  .code-block{ background:#0d1321;border:1px solid #1e2d45;border-radius:8px;padding:14px 18px;
               font-family:'JetBrains Mono',monospace;font-size:.82rem;color:#a8d8ea;line-height:1.7; }
  .step{ display:flex;gap:14px;align-items:flex-start;margin-bottom:16px; }
  .step-num{ width:28px;height:28px;border-radius:50%;background:rgba(0,212,255,.12);border:1px solid rgba(0,212,255,.3);
             color:#00d4ff;font-weight:700;font-size:.8rem;display:flex;align-items:center;justify-content:center;flex-shrink:0; }
  .step-body{ font-size:.88rem;color:#c0c8d8;line-height:1.6; }
  .step-body strong{ color:#f0f4ff; }
  table{ width:100%;border-collapse:collapse; }
  th{ background:#1a2234;color:#00d4ff;font-size:.75rem;text-transform:uppercase;letter-spacing:1px;
      padding:10px 14px;text-align:left; }
  td{ padding:9px 14px;border-bottom:1px solid #1e2d45;font-size:.85rem;color:#c0c8d8; }
  td:first-child{ color:#f0f4ff;font-weight:500; }
  #MainMenu,footer,header{ visibility:hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background:linear-gradient(135deg,#0d1321,#1a1040 50%,#0d2035);border:1px solid #1e2d45;
            border-radius:16px;padding:24px 32px;margin-bottom:24px;">
  <h1 style="font-size:1.5rem;font-weight:700;background:linear-gradient(90deg,#00d4ff,#7c3aed,#f59e0b);
              -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin:0 0 4px">
    📖 About Neural Vision
  </h1>
  <p style="color:#8892a4;font-size:.9rem;margin:0">
    Architecture guide · Grad-CAM explainer · Deployment reference
  </p>
</div>
""", unsafe_allow_html=True)

# ─── How it works ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">🔄 Inference Pipeline</div>', unsafe_allow_html=True)

steps = [
    ("Upload", "A JPG/PNG/WebP/BMP image is uploaded via the drag-and-drop widget."),
    ("Validate", "The image dimensions and file type are checked. Minimum 16×16px."),
    ("Preprocess", "PIL → RGB → <code>Resize(256)</code> → <code>CenterCrop(224)</code> → <code>ToTensor()</code> → <code>Normalize(ImageNet)</code> → <code>unsqueeze(0)</code> → shape (1,3,224,224)."),
    ("Inference", "The normalised tensor is forwarded through the selected PyTorch model. <code>torch.no_grad()</code> prevents gradient tracking for speed. Time is measured with <code>time.perf_counter()</code>."),
    ("Softmax + TopK", "<code>torch.softmax(logits, dim=-1)</code> converts raw logits to probabilities. <code>torch.topk(probs, K)</code> returns the top-K class indices and probabilities."),
    ("Label map", "Class indices are mapped to human-readable names via the ImageNet class index JSON fetched from Google Storage (cached after first load)."),
    ("Grad-CAM", "Backward hooks on the final conv layer capture gradients and activations. The CAM is computed as <code>ReLU(Σ α_k · A_k)</code>, then overlaid on the original image."),
    ("Visualise", "Results are rendered as confidence-bar pills, a 3-D Plotly chart, and a three-panel Grad-CAM display."),
]

for i, (title, desc) in enumerate(steps, 1):
    st.markdown(f"""
    <div class="step">
      <div class="step-num">{i}</div>
      <div class="step-body"><strong>{title}</strong> — {desc}</div>
    </div>
    """, unsafe_allow_html=True)

# ─── Model comparison table ────────────────────────────────────────────────────
st.markdown('<div class="section-title">🧠 Model Architectures</div>', unsafe_allow_html=True)
st.markdown("""
<div class="info-card">
<table>
  <tr><th>Model</th><th>Year</th><th>Parameters</th><th>Depth</th><th>ImageNet Top-1</th><th>Grad-CAM Layer</th><th>Best For</th></tr>
  <tr><td>ResNet-50</td><td>2015</td><td>25.5M</td><td>50</td><td>76.1%</td><td>layer4</td><td>General use · fast · reliable</td></tr>
  <tr><td>EfficientNet-B0</td><td>2019</td><td>5.3M</td><td>~18</td><td>77.1%</td><td>features</td><td>Resource-constrained environments</td></tr>
  <tr><td>VGG-16</td><td>2014</td><td>138M</td><td>16</td><td>71.6%</td><td>features</td><td>Interpretability · clean Grad-CAM</td></tr>
</table>
</div>
""", unsafe_allow_html=True)

# ─── Grad-CAM explained ────────────────────────────────────────────────────────
st.markdown('<div class="section-title">🔬 Grad-CAM Explained</div>', unsafe_allow_html=True)
col_l, col_r = st.columns([1.2, 1], gap="large")

with col_l:
    st.markdown("""
    <div class="info-card">
      <p style="color:#c0c8d8;font-size:.88rem;line-height:1.8">
        <strong style="color:#00d4ff">Grad-CAM</strong> (Gradient-weighted Class Activation Mapping)
        explains <em>why</em> a CNN made a prediction by highlighting the image
        regions that most influenced the decision.
      </p>
      <p style="color:#c0c8d8;font-size:.88rem;line-height:1.8;margin-top:10px">
        For each class <em>c</em>, the algorithm:
      </p>
      <ol style="color:#c0c8d8;font-size:.85rem;line-height:2;margin-left:16px">
        <li>Computes the gradient of the class score <em>y<sup>c</sup></em> with
            respect to the feature maps <em>A<sup>k</sup></em> of the target layer.</li>
        <li>Global-average-pools the gradients to get per-channel importance
            weights: <em>α<sub>k</sub></em>.</li>
        <li>Forms a weighted combination of the feature maps and applies ReLU
            (keeping only positive influences).</li>
      </ol>
    </div>
    """, unsafe_allow_html=True)

with col_r:
    st.markdown("""
    <div class="code-block">
<span style="color:#8892a4"># Grad-CAM core formula</span>

<span style="color:#00d4ff">score</span> = model(tensor)[0, class_idx]
score.backward()

<span style="color:#8892a4"># α_k = GAP(∂score / ∂A_k)</span>
grads   = hook.gradients   <span style="color:#8892a4"># (1,C,H,W)</span>
acts    = hook.activations <span style="color:#8892a4"># (1,C,H,W)</span>
weights = grads.mean(dim=(2,3))

<span style="color:#8892a4"># Weighted sum + ReLU</span>
cam = ReLU((weights * acts).sum(1))
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card" style="margin-top:12px">
      <div style="display:flex;gap:10px;align-items:center;margin-bottom:8px">
        <div style="width:14px;height:14px;border-radius:3px;background:#ff0000"></div>
        <span style="font-size:.82rem;color:#c0c8d8"><strong style="color:#f0f4ff">Red/Yellow</strong> — High attention</span>
      </div>
      <div style="display:flex;gap:10px;align-items:center">
        <div style="width:14px;height:14px;border-radius:3px;background:#0000ff"></div>
        <span style="font-size:.82rem;color:#c0c8d8"><strong style="color:#f0f4ff">Blue</strong> — Low attention</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

# ─── Confidence tiers ─────────────────────────────────────────────────────────
st.markdown('<div class="section-title">🎨 Confidence Tiers</div>', unsafe_allow_html=True)
st.markdown("""
<div class="info-card">
<table>
  <tr><th>Tier</th><th>Range</th><th>Hex Color</th><th>Meaning</th></tr>
  <tr><td>🔵 High</td><td>≥ 50%</td><td><code>#00d4ff</code></td><td>Model is very confident — high-probability single-class prediction</td></tr>
  <tr><td>🟢 Good</td><td>20–50%</td><td><code>#10b981</code></td><td>Clear prediction with moderate certainty</td></tr>
  <tr><td>🟡 Low</td><td>5–20%</td><td><code>#f59e0b</code></td><td>Ambiguous image — model hedging across several classes</td></tr>
  <tr><td>🟣 Trace</td><td>< 5%</td><td><code>#7c3aed</code></td><td>Very low-probability tail classes</td></tr>
</table>
</div>
""", unsafe_allow_html=True)

# ─── Quick start ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">🚀 Quick Start</div>', unsafe_allow_html=True)
st.markdown("""
<div class="code-block">
<span style="color:#8892a4"># 1. Install dependencies</span>
pip install -r requirements.txt

<span style="color:#8892a4"># 2. Run the app</span>
streamlit run app.py

<span style="color:#8892a4"># 3. Docker (optional)</span>
docker build -t neural-vision .
docker run -p 8501:8501 neural-vision

<span style="color:#8892a4"># 4. Hugging Face Spaces</span>
<span style="color:#8892a4"># → Push all files; HF auto-installs and runs.</span>
</div>
""", unsafe_allow_html=True)

# ─── File structure ────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📁 Project Structure</div>', unsafe_allow_html=True)
st.markdown("""
<div class="code-block">
neural-vision/
├── app.py                    <span style="color:#8892a4"># Main classifier page</span>
├── gradcam.py                <span style="color:#8892a4"># Grad-CAM hook implementation</span>
├── utils.py                  <span style="color:#8892a4"># Shared helpers, model registry, types</span>
├── requirements.txt          <span style="color:#8892a4"># Pinned dependencies</span>
├── Dockerfile                <span style="color:#8892a4"># Container definition</span>
├── README.md
├── .streamlit/
│   └── config.toml           <span style="color:#8892a4"># Theme + server config</span>
└── pages/
    ├── 1_📊_Analytics.py     <span style="color:#8892a4"># Session history dashboard</span>
    ├── 2_🔬_Model_Comparison.py <span style="color:#8892a4"># Side-by-side 3-model compare</span>
    └── 3_📖_About.py         <span style="color:#8892a4"># This page</span>
</div>
""", unsafe_allow_html=True)
