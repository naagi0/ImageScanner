# ImageScanner – Neural Vision Image Classifier

## 🎯 Overview

**ImageScanner** is a sleek Streamlit application that lets you upload an image and instantly get top‑10 predictions from pre‑trained PyTorch models (ResNet‑50, EfficientNet‑B0, VGG‑16).  It visualises confidence tiers, displays a 3‑D confidence chart, and offers Grad‑CAM heatmaps for explainability.  The UI follows a modern dark‑theme design with smooth gradients, custom typography, and micro‑animations for a premium feel.

---

## ✨ Features
- **Model selection** – switch between ResNet‑50, EfficientNet‑B0, and VGG‑16.
- **Top‑k predictions** – configurable number of predictions (default 10).
- **Confidence tiers** – colour‑coded badges (high, good, low, trace).
- **Grad‑CAM** – optional heatmap overlay to see where the model focuses.
- **3‑D confidence chart** – interactive Plotly scatter‑mesh visualisation.
- **Session history** – tracks runs with timestamps, model, and performance.
- **Responsive layout** – works on desktop and modern tablets.

---

## 🛠️ Technical Stack
- **Python** ≥ 3.10 (tested on 3.13)
- **Streamlit** – UI framework
- **PyTorch** – model inference
- **Plotly** – 3‑D chart
- **Pillow / OpenCV** – image handling
- **Grad‑CAM** – custom implementation (see `gradcam.py`)

---

## 🚀 Setup & Installation
1. **Clone the repository** (or download the folder).
2. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate   # Windows PowerShell
   ```
3. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   The `requirements.txt` pins compatible versions for Windows and Python 3.13.
4. **(Optional) GPU support** – if you have a CUDA‑capable GPU, install the CUDA‑enabled PyTorch wheels:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```

---

## ▶️ Running the App
```bash
streamlit run app.py
```
Open the URL shown in the terminal (usually <http://localhost:8501>) and start uploading images.

---

## 📂 Project Structure
```
ImageScanner/
├─ .venv/               # virtual environment (not tracked)
├─ app.py                # main Streamlit entry point
├─ utils.py              # shared helper functions
├─ gradcam.py            # Grad‑CAM implementation
├─ requirements.txt      # dependencies
├─ Dockerfile            # optional container build
└─ README.md             # this file
```

---

## 🧩 Customisation
- **Add new models** – extend `MODEL_REGISTRY` in `utils.py` with the model class and metadata.
- **Change colour palette** – edit the CSS variables in `app.py` (lines 50‑62).
- **Deploy** – you can containerise the app using the provided `Dockerfile` and run it on any cloud platform.

---

## 📜 License
This project is released under the **MIT License**. Feel free to fork, modify, and share!

---

## 🙏 Acknowledgements
- PyTorch team for the pretrained models.
- Streamlit for the rapid UI development.
- The open‑source community for Grad‑CAM implementations.

---

*Happy coding and enjoy exploring images with Neural Vision!*
