# ─── Neural Vision · Production Dockerfile ────────────────────────────────────
# Multi-stage build: builder installs deps, runtime is a slim final image.

# ── Stage 1: dependency builder ───────────────────────────────────────────────
FROM python:3.11-slim AS builder

# System packages needed to compile some Python wheels (opencv, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender-dev \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /install

COPY requirements.txt .

# Install into an isolated prefix so we can copy cleanly
RUN pip install --no-cache-dir --prefix=/install/deps -r requirements.txt


# ── Stage 2: slim runtime ──────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Runtime shared libs for opencv-headless
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install/deps /usr/local

# App source
WORKDIR /app
COPY . .

# Pre-download model weights at build time so the container starts instantly.
# Comment this out if you prefer to download at first run (smaller image).
RUN python - <<'EOF'
import torchvision.models as m
m.resnet50(weights=m.ResNet50_Weights.IMAGENET1K_V1)
m.efficientnet_b0(weights=m.EfficientNet_B0_Weights.IMAGENET1K_V1)
m.vgg16(weights=m.VGG16_Weights.IMAGENET1K_V1)
print("Weights cached.")
EOF

# Streamlit listens on 8501 by default
EXPOSE 8501

# Health-check — useful in orchestrated environments (k8s, ECS, etc.)
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser /app
USER appuser

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--server.maxUploadSize=200"]
