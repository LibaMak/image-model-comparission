"""
PlantVillage Vision Lab — 6 Deep Learning Architectures Compared
(CustomCNN, VGG16, ResNet50, MobileNetV2, YOLOv3-Darknet53, YOLOv8-cls)

Run locally:  streamlit run app_plantvillage.py
"""
from collections import Counter
import json
import os
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

# ---------------------------------------------------------------------------
# Configuration & asset paths
# ---------------------------------------------------------------------------
IMG = 128
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = (
    os.path.join(BASE_DIR, "project_generated_files")
    if os.path.exists(os.path.join(BASE_DIR, "project_generated_files", "class_names.json"))
    else BASE_DIR
)
asset = lambda *parts: os.path.join(DATA_DIR, *parts)

MODELS = ["CustomCNN", "VGG16", "ResNet50", "MobileNetV2", "YOLOv3-Darknet53", "YOLOv8-cls"]
AVAILABLE = [m for m in MODELS if os.path.exists(asset("models", f"{m}.pt"))]
CLASSES = json.load(open(asset("class_names.json"), encoding="utf-8"))
C2I = {c: i for i, c in enumerate(CLASSES)}

MODEL_META = {
    "CustomCNN": {
        "family": "Scratch CNN",
        "color": "#94A3B8",
        "block": "4× Conv3×3 + BatchNorm + ReLU + MaxPool",
        "activation": "ReLU",
        "strength": "Lightweight baseline trained from scratch (no ImageNet prior)",
        "equation": r"y_{i,j,k} = f\Big(\sum_{c}\sum_{u,v} W_{k,c,u,v}\, x_{c,i+u,j+v} + b_k\Big)",
    },
    "VGG16": {
        "family": "Transfer Learning",
        "color": "#38BDF8",
        "block": "13 stacked 3×3 Conv + ReLU + MaxPool + FC head",
        "activation": "ReLU",
        "strength": "Classic deep sequential feature extractor with strong accuracy",
        "equation": r"y_{i,j,k} = \mathrm{ReLU}\Big(\sum_{c}\sum_{u,v} W_{k,c,u,v}\, x_{c,i+u,j+v} + b_k\Big)",
    },
    "ResNet50": {
        "family": "Transfer Learning",
        "color": "#22C55E",
        "block": "Bottleneck residual blocks (1×1 → 3×3 → 1×1) + skip connections",
        "activation": "ReLU",
        "strength": "Highest test accuracy (98.33%) with smooth gradient flow",
        "equation": r"y = \mathcal{F}(x, \{W_i\}) + x \quad (\text{identity shortcut resolves vanishing gradients})",
    },
    "MobileNetV2": {
        "family": "Transfer Learning",
        "color": "#14B8A6",
        "block": "Inverted residuals + depthwise-separable convolutions",
        "activation": "ReLU6",
        "strength": "Edge-ready winner: 97.87% accuracy with only 2.27M parameters",
        "equation": r"y = x + \mathrm{PW}\big(\mathrm{DW}(\mathrm{PW}_{\text{expand}}(x))\big)",
    },
    "YOLOv3-Darknet53": {
        "family": "YOLO Family",
        "color": "#F59E0B",
        "block": "Darknet-53 residual blocks + LeakyReLU backbone",
        "activation": "LeakyReLU (0.1)",
        "strength": "Runner-up accuracy (98.28%) with largest capacity (40.6M params)",
        "equation": r"y = x + \mathcal{F}(x), \quad f(x) = \max(0.1x,\, x)",
    },
    "YOLOv8-cls": {
        "family": "YOLO Family",
        "color": "#A78BFA",
        "block": "Conv+BN+SiLU + C2f cross-stage partial blocks + pooling",
        "activation": "SiLU (Swish)",
        "strength": "Compact modern backbone (1.49M params) via Ultralytics pipeline",
        "equation": r"f(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}",
    },
}
SOFTMAX_EQ = r"\text{Classifier head: } z = Wh + b, \qquad p_c = \frac{e^{z_c}}{\sum_{j=1}^{38} e^{z_j}}"

# Built-in real PlantVillage sample crops (extracted on demand from bundled PNGs)
BUILTIN_SAMPLES = [
    ("Cherry — Healthy (Unseen Test)", "unseen_predictions.png", (2109, 30, 2769, 690), "Cherry_(including_sour)___healthy", "Clean baseline leaf from the held-out unseen set."),
    ("Squash — Powdery Mildew (Unseen Test)", "unseen_predictions.png", (31, 30, 691, 690), "Squash___Powdery_mildew", "Distinct white powdery fungal coating on leaf surface."),
    ("Tomato — Spider Mites (Unseen · Hard)", "unseen_predictions.png", (1416, 30, 2076, 690), "Tomato___Spider_mites Two-spotted_spider_mite", "Subtle stippling pest damage inside 10 similar tomato classes."),
    ("Tomato — Mosaic Virus (Unseen · Hard)", "unseen_predictions.png", (724, 30, 1384, 690), "Tomato___Tomato_mosaic_virus", "Fine-grained viral mottling pattern — tough for scratch CNN."),
    ("Tomato — Late Blight (Severe Disease)", "dataset_samples.png", (623, 61, 1186, 624), "Tomato___Late_blight", "Heavy necrotic lesions and yellowing across leaf tissue."),
    ("Apple — Apple Scab (Fruit Tree)", "dataset_samples.png", (623, 684, 1186, 1246), "Apple___Apple_scab", "Dark olive-brown scab lesions on an orchard leaf."),
    ("Corn — Gray Leaf Spot (Monocot)", "dataset_samples.png", (1215, 684, 1778, 1246), "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Long striped monocot leaf — distinct shape & lesion texture."),
    ("Pepper Bell — Healthy", "dataset_samples.png", (1215, 61, 1778, 624), "Pepper,_bell___healthy", "Smooth, vibrant healthy pepper leaf baseline."),
]

TF = transforms.Compose([
    transforms.Resize((IMG, IMG)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def pretty_label(cls: str) -> str:
    return cls.replace("___", " — ").replace("_", " ")

def split_label(cls: str):
    parts = cls.split("___", 1)
    crop = parts[0].replace("_", " ").replace(", bell", " (Bell)")
    cond = parts[1].replace("_", " ") if len(parts) > 1 else "unknown"
    is_healthy = cond.strip().lower() == "healthy"
    return crop, ("Healthy" if is_healthy else cond), is_healthy

# ---------------------------------------------------------------------------
# Page setup & Botanical Dark CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PlantVillage Vision Lab — 6 Models Compared",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1420px; }
  .pv-hero {
    background: linear-gradient(125deg, #0F231C 0%, #132A22 55%, #0D1B1E 100%);
    border: 1px solid #224436;
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28);
  }
  .pv-pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #4ADE80;
    background: rgba(34, 197, 94, 0.14);
    border: 1px solid rgba(34, 197, 94, 0.35);
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.6rem;
  }
  .pv-hero h1 {
    margin: 0;
    font-size: 1.95rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #F0FDF4;
    line-height: 1.2;
  }
  .pv-hero p {
    margin: 0.45rem 0 0 0;
    font-size: 0.96rem;
    color: #A7C4B8;
  }
  .pv-kpi {
    background: #131F1B;
    border: 1px solid #21372F;
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
    height: 100%;
  }
  .pv-kpi-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #8FB0A2;
    font-weight: 600;
  }
  .pv-kpi-val {
    font-size: 1.45rem;
    font-weight: 800;
    color: #EDF7F2;
    margin: 0.15rem 0;
  }
  .pv-kpi-sub {
    font-size: 0.8rem;
    color: #4ADE80;
    font-weight: 500;
  }
  .pv-verdict {
    border-radius: 14px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.9rem;
    border: 1px solid #21372F;
  }
  .pv-verdict-healthy {
    background: linear-gradient(120deg, rgba(22, 101, 52, 0.38) 0%, #131F1B 70%);
    border-left: 5px solid #22C55E;
  }
  .pv-verdict-disease {
    background: linear-gradient(120deg, rgba(180, 83, 9, 0.36) 0%, #131F1B 70%);
    border-left: 5px solid #F59E0B;
  }
  .pv-verdict-uncertain {
    background: linear-gradient(120deg, rgba(153, 27, 27, 0.35) 0%, #131F1B 70%);
    border-left: 5px solid #EF4444;
  }
  .pv-badge {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-left: 0.5rem;
    vertical-align: middle;
  }
  .pv-badge-ok { background: rgba(34, 197, 94, 0.2); color: #86EFAC; border: 1px solid rgba(34, 197, 94, 0.4); }
  .pv-badge-warn { background: rgba(245, 158, 11, 0.2); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.4); }
  .pv-badge-low { background: rgba(239, 68, 68, 0.2); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.4); }
  .pv-card {
    background: #131F1B;
    border: 1px solid #21372F;
    border-radius: 12px;
    padding: 0.95rem 1.05rem;
    margin-bottom: 0.65rem;
    height: 100%;
  }
  .pv-card h4 { margin: 0 0 0.3rem 0; color: #F0FDF4; font-size: 1rem; }
  .pv-card p { margin: 0.18rem 0; color: #B4CDC2; font-size: 0.84rem; line-height: 1.4; }
  .pv-muted { color: #8FB0A2; font-size: 0.83rem; }
  div[data-baseweb="tab-list"] { gap: 0.35rem; }
  button[data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    padding: 0.55rem 1rem;
    font-weight: 600;
  }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cached data & model loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model weights...")
def get_model(name: str):
    path = asset("models", f"{name}.pt")
    if name == "YOLOv8-cls":
        from ultralytics import YOLO
        return YOLO(path)
    return torch.jit.load(path, map_location="cpu").eval()

@st.cache_data
def load_csv(filename: str):
    p = asset(filename)
    return pd.read_csv(p) if os.path.exists(p) else None

@st.cache_data
def load_json(filename: str):
    p = asset(filename)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None

@st.cache_data
def get_params(name: str):
    m = get_model(name)
    mod = m.model if name == "YOLOv8-cls" else m
    return {n: p.detach().float().cpu().numpy() for n, p in mod.named_parameters()}

@st.cache_data
def load_builtin_samples():
    cache = {}
    out = []
    for label, fname, box, gt, note in BUILTIN_SAMPLES:
        fp = asset(fname)
        if not os.path.exists(fp):
            continue
        if fname not in cache:
            cache[fname] = Image.open(fp).convert("RGB")
        crop = cache[fname].crop(box)
        out.append({"label": label, "image": crop, "gt": gt, "note": note})
    return out

def predict_with_timing(name: str, img: Image.Image):
    m = get_model(name)
    t0 = time.perf_counter()
    if name == "YOLOv8-cls":
        r = m.predict(img, imgsz=IMG, verbose=False)[0]
        p = np.zeros(len(CLASSES), dtype=np.float32)
        raw = r.probs.data.cpu().numpy()
        for i, c in r.names.items():
            if c in C2I:
                p[C2I[c]] = raw[i]
    else:
        x = TF(img).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(m(x).float(), dim=1)[0].numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return p, latency_ms

def apply_perturbations(img: Image.Image, rot_deg: int, brightness: float, blur_r: float, noise_std: int):
    out = img.copy()
    if rot_deg != 0:
        out = out.rotate(rot_deg, resample=Image.BICUBIC, fillcolor=(128, 128, 128))
    if abs(brightness - 1.0) > 1e-3:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    if blur_r > 0:
        out = out.filter(ImageFilter.GaussianBlur(radius=blur_r))
    if noise_std > 0:
        arr = np.asarray(out, dtype=np.float32)
        arr += np.random.default_rng(42).normal(0, noise_std, arr.shape)
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return out

def heat_colormap(norm_map: np.ndarray) -> np.ndarray:
    """Pure-numpy RGB inferno/turbo-like colormap for [0, 1] 2D saliency map."""
    v = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.6 * v - 0.1, 0.0, 1.0)
    g = np.clip(1.5 - 2.6 * np.abs(v - 0.55), 0.0, 1.0)
    b = np.clip(1.0 - 2.2 * v, 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)

def saliency_overlay(name: str, img: Image.Image, cls_idx: int):
    """Compute input-gradient saliency without mutating cached model parameters."""
    m = get_model(name)
    x = TF(img).unsqueeze(0).clone().detach().requires_grad_(True)
    logits = m(x).float()
    score = logits[0, cls_idx]
    grads = torch.autograd.grad(score, x, retain_graph=False, create_graph=False)[0]
    sal = grads[0].detach().abs().max(dim=0)[0].cpu().numpy()
    p_hi = np.percentile(sal, 99.0) + 1e-8
    sal = np.clip(sal / p_hi, 0.0, 1.0)
    sal_img = Image.fromarray((sal * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
    sal_n = np.asarray(sal_img, dtype=np.float32) / 255.0
    base = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    heat = heat_colormap(sal_n)
    alpha = (0.18 + 0.62 * sal_n)[..., None]
    blend = np.clip(base * (1.0 - alpha) + heat * alpha, 0.0, 1.0)
    return Image.fromarray((blend * 255).astype(np.uint8))

def dark_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeOpacity=0)
        .configure(background="transparent")
        .configure_axis(
            gridColor="#1E332B",
            domainColor="#2A463B",
            tickColor="#2A463B",
            labelColor="#B4CDC2",
            titleColor="#EDF7F2",
        )
        .configure_legend(labelColor="#D1E7DD", titleColor="#EDF7F2")
        .configure_title(color="#EDF7F2", fontSize=14, anchor="start")
    )

# Load summary data
res_df = load_csv("results_table.csv")
init_df = load_csv("init_sources.csv")
cfg_df = load_csv("training_config.csv")
ws_df = load_csv("weights_summary.csv")
hist_data = load_json("history.json")
samples = load_builtin_samples()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌿 PlantVillage Lab")
    st.caption("Interactive 6-architecture deep learning benchmark & live diagnosis studio.")
    st.divider()

    selected_models = st.multiselect(
        "Active models to compare",
        options=AVAILABLE,
        default=AVAILABLE,
        help="Pick 2+ models (e.g. CustomCNN vs ResNet50) for a focused head-to-head demo.",
    )
    if not selected_models:
        selected_models = AVAILABLE
        st.warning("At least one model must be active — showing all available models.")

    conf_threshold = st.slider(
        "Confidence warning threshold",
        min_value=0.30,
        max_value=0.95,
        value=0.65,
        step=0.05,
        help="Flags predictions below this confidence as uncertain / potential out-of-distribution input.",
    )

    st.divider()
    with st.expander("🎤 Presenter Viva Notes"):
        st.markdown(
            "- **Transfer Learning wins:** `ResNet50` (**98.33%**) beats scratch `CustomCNN` (**85.25%**) by **+13.1%**.\n"
            "- **Best edge model:** `MobileNetV2` reaches **97.87%** with only **2.27M** params (**10× smaller** than ResNet50).\n"
            "- **Augmentation boundary:** Training used `±15°` rotation — use the Robustness Lab to test larger rotations/blur.\n"
            "- **Closed-set Softmax caveat:** Always warn that non-leaf photos still get forced into one of 38 classes."
        )

    st.caption("Dataset: PlantVillage · 38 classes · 128×128 RGB · 5 epochs")

# ---------------------------------------------------------------------------
# Hero Header & KPI Strip
# ---------------------------------------------------------------------------
st.markdown("""
<div class="pv-hero">
  <div class="pv-pill">🌿 Deep Learning Vision Lab · 6 Architectures</div>
  <h1>PlantVillage Crop Disease Classifier</h1>
  <p>Compare <b>CustomCNN</b> (from scratch), <b>VGG16</b>, <b>ResNet50</b>, <b>MobileNetV2</b>, <b>YOLOv3-Darknet53</b>, and <b>YOLOv8-cls</b> across accuracy, latency, robustness, saliency attention, and learned weights.</p>
</div>
""", unsafe_allow_html=True)

if res_df is not None and not res_df.empty:
    best_row = res_df.loc[res_df["Accuracy"].idxmax()]
    eff_df = res_df.copy()
    eff_df["Acc_per_M"] = eff_df["Accuracy"] / (eff_df["Params"] / 1e6)
    mobile_row = eff_df.loc[eff_df["Model"] == "MobileNetV2"].iloc[0] if "MobileNetV2" in eff_df["Model"].values else best_row
    scratch_acc = float(res_df.loc[res_df["Model"] == "CustomCNN", "Accuracy"].iloc[0]) if "CustomCNN" in res_df["Model"].values else 0.0
    delta_pp = (float(best_row["Accuracy"]) - scratch_acc) * 100.0
    crops_set = sorted({c.split("___")[0].replace("_", " ").replace(", bell", " (Bell)") for c in CLASSES})

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="pv-kpi"><div class="pv-kpi-label">Best Test Accuracy</div>'
        f'<div class="pv-kpi-val">{best_row["Accuracy"]*100:.2f}%</div>'
        f'<div class="pv-kpi-sub">🏆 {best_row["Model"]} (+{delta_pp:.1f} pp vs scratch)</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="pv-kpi"><div class="pv-kpi-label">Most Efficient (Edge)</div>'
        f'<div class="pv-kpi-val">{mobile_row["Accuracy"]*100:.2f}%</div>'
        f'<div class="pv-kpi-sub">⚡ {mobile_row["Model"]} · {mobile_row["Params"]/1e6:.2f}M params</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="pv-kpi"><div class="pv-kpi-label">Classification Scope</div>'
        f'<div class="pv-kpi-val">{len(CLASSES)} Classes</div>'
        f'<div class="pv-kpi-sub">🌱 {len(crops_set)} crop species · 2,210 unseen test imgs</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="pv-kpi"><div class="pv-kpi-label">Active Models</div>'
        f'<div class="pv-kpi-val">{len(selected_models)} / {len(AVAILABLE)}</div>'
        f'<div class="pv-kpi-sub">🖥️ Live CPU inference & saliency maps</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 5 Presentation Tabs
# ---------------------------------------------------------------------------
tab_diag, tab_bench, tab_train, tab_arch, tab_data = st.tabs([
    "🔬 Live Diagnosis",
    "🏆 Benchmark & Efficiency",
    "📈 Training & Error Analysis",
    "🧠 Architecture & Weights",
    "🌱 Dataset & 38 Classes",
])

# ===========================================================================
# TAB 1 — LIVE DIAGNOSIS & MODEL SHOWDOWN
# ===========================================================================
with tab_diag:
    left_ctrl, right_out = st.columns([1.05, 1.95], gap="large")

    input_img = None
    gt_label = None
    sample_note = None

    with left_ctrl:
        src_mode = st.radio(
            "Input source",
            ["Built-in Demo Gallery", "Upload Leaf Photo"],
            horizontal=True,
        )
        if src_mode == "Built-in Demo Gallery" and samples:
            sample_names = [s["label"] for s in samples]
            chosen_name = st.selectbox("Choose a demo leaf scenario", sample_names)
            chosen = next(s for s in samples if s["label"] == chosen_name)
            input_img = chosen["image"]
            gt_label = chosen["gt"]
            sample_note = chosen["note"]
            gt_crop, gt_cond, gt_h = split_label(gt_label)
            st.caption(f"**Scenario:** {sample_note}  \n**Ground truth:** `{gt_crop} — {gt_cond}`")
        else:
            up = st.file_uploader("Upload a leaf photo (JPG / PNG)", type=["jpg", "jpeg", "png"])
            if up is not None:
                input_img = Image.open(up).convert("RGB")
                st.caption("Custom uploaded image (ground truth unknown).")

        # Live Robustness Stress-Test Lab
        with st.expander("🧪 Robustness Stress-Test Lab (Live Perturbation)", expanded=False):
            st.caption("Perturb the leaf in real time to show how models handle real-world smartphone issues beyond the ±15° training augmentation.")
            c_r, c_b = st.columns(2)
            rot_deg = c_r.slider("Rotation (°)", 0, 180, 0, step=15)
            brightness = c_b.slider("Brightness", 0.4, 1.5, 1.0, step=0.05)
            c_bl, c_n = st.columns(2)
            blur_r = c_bl.slider("Gaussian Blur", 0.0, 3.0, 0.0, step=0.25)
            noise_std = c_n.slider("Sensor Noise", 0, 30, 0, step=2)

        perturbed = (rot_deg != 0 or abs(brightness - 1.0) > 1e-3 or blur_r > 0 or noise_std > 0)
        if input_img is not None:
            eval_img = apply_perturbations(input_img, rot_deg, brightness, blur_r, noise_std)
            if perturbed:
                ic1, ic2 = st.columns(2)
                ic1.image(input_img, caption="Original", width="stretch")
                ic2.image(eval_img, caption=f"Perturbed ({rot_deg}°, {brightness:.2f}×, blur {blur_r})", width="stretch")
            else:
                st.image(eval_img, caption="Model Input (resized internally to 128×128)", width="stretch")
        else:
            eval_img = None

        st.markdown("#### Quick Explainability")
        show_saliency = st.toggle("Show AI Attention (Saliency Maps)", value=True)

    with right_out:
        if eval_img is None:
            st.info("Pick a leaf from the **Built-in Demo Gallery** or upload your own leaf photo to run all models side by side.")
        else:
            rows = []
            probs_map = {}
            for mname in selected_models:
                p, lat_ms = predict_with_timing(mname, eval_img)
                probs_map[mname] = p
                top3 = np.argsort(p)[::-1][:3]
                pred_cls = CLASSES[top3[0]]
                conf = float(p[top3[0]])
                crop, cond, is_h = split_label(pred_cls)
                row = {
                    "Model": mname,
                    "Crop": crop,
                    "Condition": cond,
                    "Status": "Healthy" if is_h else "Diseased",
                    "Confidence": round(conf, 4),
                    "Latency (ms)": round(lat_ms, 1),
                    "Match": ("✅ Correct" if pred_cls == gt_label else "❌ Wrong") if gt_label else "—",
                    "Top-3": " · ".join(f"{pretty_label(CLASSES[i])} ({p[i]*100:.1f}%)" for i in top3),
                    "_cls": pred_cls,
                    "_idx": int(top3[0]),
                }
                rows.append(row)

            df_pred = pd.DataFrame(rows)
            # Consensus verdict (weighted by confidence / majority vote)
            votes = Counter(df_pred["_cls"].tolist())
            cons_cls, cons_count = votes.most_common(1)[0]
            cons_crop, cons_cond, cons_healthy = split_label(cons_cls)
            mean_conf = float(df_pred["Confidence"].mean())
            fastest_row = df_pred.loc[df_pred["Latency (ms)"].idxmin()]
            low_conf = mean_conf < conf_threshold

            if low_conf:
                v_class, b_class, b_text = "pv-verdict-uncertain", "pv-badge-low", "Low Confidence / Uncertain"
            elif cons_healthy:
                v_class, b_class, b_text = "pv-verdict-healthy", "pv-badge-ok", "Healthy Leaf"
            else:
                v_class, b_class, b_text = "pv-verdict-disease", "pv-badge-warn", "Disease Detected"

            gt_html = ""
            if gt_label is not None:
                n_correct = int((df_pred["_cls"] == gt_label).sum())
                gt_html = f" &nbsp;|&nbsp; **Ground-Truth Match:** {n_correct}/{len(df_pred)} correct"

            st.markdown(
                f'<div class="pv-verdict {v_class}">'
                f'<div class="pv-kpi-label">Ensemble Consensus Diagnosis</div>'
                f'<div style="font-size:1.38rem;font-weight:800;color:#F0FDF4;margin-top:0.2rem;">'
                f'{cons_crop} — {cons_cond} <span class="pv-badge {b_class}">{b_text}</span></div>'
                f'<div style="font-size:0.86rem;color:#C4DDD2;margin-top:0.35rem;">'
                f'Agreement: <b>{cons_count}/{len(df_pred)} models</b> &nbsp;·&nbsp; '
                f'Avg Confidence: <b>{mean_conf*100:.1f}%</b> &nbsp;·&nbsp; '
                f'Fastest: <b>{fastest_row["Model"]} ({fastest_row["Latency (ms)"]:.1f} ms)</b>'
                f'{gt_html}</div></div>',
                unsafe_allow_html=True,
            )

            if low_conf:
                st.warning(
                    f"Average confidence (**{mean_conf*100:.1f}%**) is below your warning threshold (**{conf_threshold*100:.0f}%**). "
                    "This leaf may be heavily degraded, ambiguous, or **out-of-distribution (non-leaf)** — remember a closed-set Softmax model always forces a prediction among the 38 classes."
                )

            # Side-by-side results table with progress bar
            show_cols = ["Model", "Crop", "Condition", "Confidence", "Latency (ms)"]
            if gt_label is not None:
                show_cols.append("Match")
            show_cols.append("Top-3")
            st.dataframe(
                df_pred[show_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="%.1%"
                    ),
                    "Latency (ms)": st.column_config.NumberColumn("Latency (ms)", format="%.1f"),
                },
            )

            # Interactive side-by-side Altair charts
            ch1, ch2 = st.columns(2)
            with ch1:
                bars = alt.Chart(df_pred).mark_bar(cornerRadiusEnd=6).encode(
                    x=alt.X("Model:N", sort=selected_models, title=None, axis=alt.Axis(labelAngle=-22)),
                    y=alt.Y("Confidence:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Top-1 Confidence"),
                    color=alt.Color("Model:N", scale=alt.Scale(
                        domain=list(MODEL_META.keys()),
                        range=[MODEL_META[m]["color"] for m in MODEL_META],
                    ), legend=None),
                    tooltip=["Model", "Crop", "Condition", alt.Tooltip("Confidence:Q", format=".1%"), "Latency (ms)"],
                )
                rule = alt.Chart(pd.DataFrame({"t": [conf_threshold]})).mark_rule(
                    color="#EF4444", strokeDash=[5, 4], strokeWidth=1.8
                ).encode(y="t:Q")
                st.altair_chart(
                    dark_chart((bars + rule).properties(title="Confidence vs Threshold", height=250)),
                    width="stretch",
                )

            with ch2:
                lat_chart = alt.Chart(df_pred).mark_bar(cornerRadiusEnd=6).encode(
                    x=alt.X("Model:N", sort=alt.EncodingSortField(field="Latency (ms)", order="ascending"), title=None, axis=alt.Axis(labelAngle=-22)),
                    y=alt.Y("Latency (ms):Q", title="CPU Inference Time (ms)"),
                    color=alt.Color("Model:N", scale=alt.Scale(
                        domain=list(MODEL_META.keys()),
                        range=[MODEL_META[m]["color"] for m in MODEL_META],
                    ), legend=None),
                    tooltip=["Model", alt.Tooltip("Latency (ms):Q", format=".1f"), "Crop", "Condition"],
                ).properties(title="Inference Speed (Lower is Faster)", height=250)
                st.altair_chart(dark_chart(lat_chart), width="stretch")

            # Saliency Explainability Section
            if show_saliency:
                torch_models = [m for m in selected_models if m != "YOLOv8-cls"]
                if len(torch_models) >= 1:
                    st.markdown("#### 🔍 Where Are the Models Looking? (Input-Gradient Saliency)")
                    st.caption("Warmer regions (yellow/red) indicate pixels that most strongly drove each model's top-1 prediction. Compare how scratch `CustomCNN` vs pretrained `ResNet50` focus on lesion edges vs background.")
                    default_a = "CustomCNN" if "CustomCNN" in torch_models else torch_models[0]
                    default_b = "ResNet50" if "ResNet50" in torch_models else (torch_models[1] if len(torch_models) > 1 else torch_models[0])
                    sc1, sc2 = st.columns(2)
                    m_a = sc1.selectbox("Left heatmap model", torch_models, index=torch_models.index(default_a), key="sal_a")
                    m_b = sc2.selectbox("Right heatmap model", torch_models, index=torch_models.index(default_b), key="sal_b")
                    for col, m_pick in [(sc1, m_a), (sc2, m_b)]:
                        mrow = df_pred.loc[df_pred["Model"] == m_pick].iloc[0]
                        try:
                            ov = saliency_overlay(m_pick, eval_img, int(mrow["_idx"]))
                            col.image(
                                ov,
                                caption=f"{m_pick} → {mrow['Crop']}: {mrow['Condition']} ({mrow['Confidence']*100:.1f}%)",
                                width="stretch",
                            )
                        except Exception as exc:
                            col.warning(f"Saliency unavailable for {m_pick}: {exc}")
                else:
                    st.info("Select at least one PyTorch model (e.g. CustomCNN, ResNet50, MobileNetV2) to render saliency heatmaps.")

# ===========================================================================
# TAB 2 — BENCHMARK & EFFICIENCY ANALYSIS
# ===========================================================================
with tab_bench:
    if res_df is None or res_df.empty:
        st.info("`results_table.csv` not found.")
    else:
        mdf = res_df.copy()
        mdf["Params (M)"] = mdf["Params"] / 1e6
        mdf["Acc / 1M Params"] = mdf["Accuracy"] * 100.0 / mdf["Params (M)"]
        mdf["Family"] = mdf["Model"].map(lambda x: MODEL_META.get(x, {}).get("family", "Other"))
        if init_df is not None:
            mdf = mdf.merge(init_df, on="Model", how="left")
        mdf = mdf.sort_values("Accuracy", ascending=False).reset_index(drop=True)

        st.subheader("Unseen Test Set Leaderboard (2,210 Images)")
        disp_cols = ["Model", "Family", "Accuracy", "Precision", "Recall", "F1", "Params (M)", "Train time (s)"]
        if "Starting weights" in mdf.columns:
            disp_cols.append("Starting weights")
        st.dataframe(
            mdf[disp_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0.0, max_value=1.0, format="%.4f"),
                "Precision": st.column_config.ProgressColumn("Precision", min_value=0.0, max_value=1.0, format="%.4f"),
                "Recall": st.column_config.ProgressColumn("Recall", min_value=0.0, max_value=1.0, format="%.4f"),
                "F1": st.column_config.ProgressColumn("F1 Score", min_value=0.0, max_value=1.0, format="%.4f"),
                "Params (M)": st.column_config.NumberColumn("Params (M)", format="%.2f"),
                "Train time (s)": st.column_config.NumberColumn("Train Time (s)", format="%.1f"),
            },
        )

        bc1, bc2 = st.columns([1.15, 1.0], gap="large")
        with bc1:
            scatter = alt.Chart(mdf).mark_circle(opacity=0.92, stroke="#0B1210", strokeWidth=1.5).encode(
                x=alt.X("Params (M):Q", scale=alt.Scale(type="log"), title="Model Parameters (Millions, log scale)"),
                y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0.82, 1.0]), axis=alt.Axis(format="%"), title="Test Accuracy"),
                size=alt.Size("Train time (s):Q", scale=alt.Scale(range=[280, 1400]), legend=alt.Legend(title="Train Time (s)")),
                color=alt.Color("Family:N", scale=alt.Scale(
                    domain=["Scratch CNN", "Transfer Learning", "YOLO Family"],
                    range=["#94A3B8", "#22C55E", "#F59E0B"],
                )),
                tooltip=["Model", "Family", alt.Tooltip("Accuracy:Q", format=".4f"), alt.Tooltip("Params (M):Q", format=".2f"), "Train time (s)"],
            )
            labels = alt.Chart(mdf).mark_text(
                align="left", dx=14, dy=-8, fontSize=11, fontWeight="bold", color="#EDF7F2"
            ).encode(
                x=alt.X("Params (M):Q", scale=alt.Scale(type="log")),
                y=alt.Y("Accuracy:Q", scale=alt.Scale(domain=[0.82, 1.0])),
                text="Model:N",
            )
            st.altair_chart(
                dark_chart((scatter + labels).properties(title="Accuracy vs Parameters (Efficiency Pareto View)", height=340)),
                width="stretch",
            )

        with bc2:
            zoom_y = st.toggle("Zoom Y-axis (80%–100%) to highlight differences", value=True)
            long_m = mdf.melt(id_vars=["Model"], value_vars=["Accuracy", "Precision", "Recall", "F1"], var_name="Metric", value_name="Score")
            metric_chart = alt.Chart(long_m).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("Model:N", sort=mdf["Model"].tolist(), title=None, axis=alt.Axis(labelAngle=-25)),
                xOffset="Metric:N",
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0.80, 1.0] if zoom_y else [0.0, 1.0]), axis=alt.Axis(format="%"), title="Score"),
                color=alt.Color("Metric:N", scale=alt.Scale(
                    domain=["Accuracy", "Precision", "Recall", "F1"],
                    range=["#22C55E", "#38BDF8", "#F59E0B", "#A78BFA"],
                )),
                tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")],
            ).properties(title="Macro Metrics Comparison", height=306)
            st.altair_chart(dark_chart(metric_chart), width="stretch")

        st.markdown("#### Key Research Takeaways")
        ic1, ic2, ic3 = st.columns(3)
        ic1.markdown(
            '<div class="pv-card"><h4>🚀 Transfer Learning Leap</h4>'
            '<p>ImageNet-pretrained backbones jump from <b>85.25%</b> (CustomCNN) to <b>97.0%–98.33%</b> in just 5 epochs — proving pretrained edge/texture filters massively cut data & training needs.</p></div>',
            unsafe_allow_html=True,
        )
        ic2.markdown(
            '<div class="pv-card"><h4>⚡ MobileNetV2 Sweet Spot</h4>'
            '<p>At <b>2.27M params</b>, MobileNetV2 achieves <b>97.87%</b> accuracy — only <b>0.46%</b> behind ResNet50 (23.6M) and <b>0.41%</b> behind YOLOv3 (40.6M), making it ideal for mobile farm apps.</p></div>',
            unsafe_allow_html=True,
        )
        ic3.markdown(
            '<div class="pv-card"><h4>🎯 YOLO Backbone Trade-off</h4>'
            '<p><b>YOLOv3-Darknet53</b> delivers <b>98.28%</b> (nearly tied for #1) using massive capacity, while ultra-compact <b>YOLOv8-cls</b> (1.49M params) hits <b>92.26%</b> with Ultralytics defaults.</p></div>',
            unsafe_allow_html=True,
        )

# ===========================================================================
# TAB 3 — TRAINING DYNAMICS & ERROR ANALYSIS
# ===========================================================================
with tab_train:
    if hist_data:
        rows_h = []
        for mname, hd in hist_data.items():
            n_ep = len(hd.get("val_acc", []))
            for e in range(n_ep):
                rows_h.append({
                    "Model": mname,
                    "Epoch": e + 1,
                    "Val Accuracy": hd["val_acc"][e],
                    "Val Loss": hd["val_loss"][e],
                    "Train Loss": hd["train_loss"][e] if "train_loss" in hd else None,
                    "Train Accuracy": hd["train_acc"][e] if "train_acc" in hd else None,
                })
        hdf = pd.DataFrame(rows_h)

        tc1, tc2 = st.columns(2, gap="large")
        with tc1:
            acc_line = alt.Chart(hdf).mark_line(point=True, strokeWidth=2.6).encode(
                x=alt.X("Epoch:O", title="Epoch"),
                y=alt.Y("Val Accuracy:Q", scale=alt.Scale(domain=[0.48, 1.0]), axis=alt.Axis(format="%"), title="Validation Accuracy"),
                color=alt.Color("Model:N", scale=alt.Scale(
                    domain=list(MODEL_META.keys()),
                    range=[MODEL_META[m]["color"] for m in MODEL_META],
                )),
                tooltip=["Model", "Epoch", alt.Tooltip("Val Accuracy:Q", format=".4f")],
            ).properties(title="Validation Accuracy Convergence", height=300)
            st.altair_chart(dark_chart(acc_line), width="stretch")

        with tc2:
            loss_line = alt.Chart(hdf).mark_line(point=True, strokeWidth=2.6).encode(
                x=alt.X("Epoch:O", title="Epoch"),
                y=alt.Y("Val Loss:Q", title="Validation Loss"),
                color=alt.Color("Model:N", scale=alt.Scale(
                    domain=list(MODEL_META.keys()),
                    range=[MODEL_META[m]["color"] for m in MODEL_META],
                )),
                tooltip=["Model", "Epoch", alt.Tooltip("Val Loss:Q", format=".4f")],
            ).properties(title="Validation Loss Drop", height=300)
            st.altair_chart(dark_chart(loss_line), width="stretch")

        st.markdown("#### Single-Model Epoch Drilldown")
        hk = st.selectbox("Inspect training history for model", list(hist_data.keys()), key="hist_sel")
        sub = hdf[hdf["Model"] == hk].drop(columns=["Model"]).reset_index(drop=True)
        sc1, sc2 = st.columns([1.15, 1.0])
        with sc1:
            melt_cols = ["Train Loss", "Val Loss"] if sub["Train Loss"].notna().all() else ["Val Loss"]
            loss_df = sub.melt(id_vars=["Epoch"], value_vars=melt_cols, var_name="Split", value_name="Loss")
            sl_chart = alt.Chart(loss_df).mark_line(point=True, strokeWidth=2.8).encode(
                x="Epoch:O",
                y="Loss:Q",
                color=alt.Color("Split:N", scale=alt.Scale(range=["#38BDF8", "#F59E0B"])),
                tooltip=["Epoch", "Split", alt.Tooltip("Loss:Q", format=".4f")],
            ).properties(title=f"{hk} — Loss Curve", height=230)
            st.altair_chart(dark_chart(sl_chart), width="stretch")
        with sc2:
            st.dataframe(sub, width="stretch", hide_index=True)
            if sub["Train Accuracy"].isna().all():
                st.caption("Note: Ultralytics YOLOv8-cls logs `train_loss`, `val_loss`, and `val_acc` per epoch (no `train_acc` column).")

    st.divider()
    st.subheader("Visual Diagnostics & Confusion Matrix")
    g1, g2 = st.columns(2)
    if os.path.exists(asset("confusion_best.png")):
        g1.image(asset("confusion_best.png"), caption="Row-normalised confusion matrix — ResNet50 (best model). Nearly pure diagonal; faint errors cluster in similar Tomato sub-classes (28–34).", width="stretch")
    if os.path.exists(asset("training_curves.png")):
        g2.image(asset("training_curves.png"), caption="Full 5-epoch training & validation curves generated during notebook evaluation.", width="stretch")
    if os.path.exists(asset("unseen_predictions.png")):
        st.image(asset("unseen_predictions.png"), caption="Sample held-out unseen PlantVillage test images used in the notebook & built-in gallery.", width="stretch")

    if cfg_df is not None:
        st.subheader("Training Configuration")
        mid = (len(cfg_df) + 1) // 2
        cc1, cc2 = st.columns(2)
        cc1.dataframe(cfg_df.iloc[:mid], width="stretch", hide_index=True)
        cc2.dataframe(cfg_df.iloc[mid:], width="stretch", hide_index=True)

# ===========================================================================
# TAB 4 — ARCHITECTURE & WEIGHT INSPECTOR
# ===========================================================================
with tab_arch:
    st.subheader("6 Architectures at a Glance")
    row1 = st.columns(3)
    row2 = st.columns(3)
    for col, mname in zip(row1 + row2, MODELS):
        meta = MODEL_META[mname]
        p_txt = ""
        if res_df is not None and mname in res_df["Model"].values:
            rr = res_df.loc[res_df["Model"] == mname].iloc[0]
            p_txt = f" · <b>{rr['Accuracy']*100:.2f}%</b> · {rr['Params']/1e6:.2f}M params"
        col.markdown(
            f'<div class="pv-card" style="border-top:3px solid {meta["color"]}">'
            f'<h4>{mname}</h4>'
            f'<p style="color:{meta["color"]};font-weight:700;font-size:0.75rem;text-transform:uppercase;">{meta["family"]}{p_txt}</p>'
            f'<p><b>Block:</b> {meta["block"]}</p>'
            f'<p><b>Activation:</b> {meta["activation"]}</p>'
            f'<p class="pv-muted">{meta["strength"]}</p></div>',
            unsafe_allow_html=True,
        )

    st.divider()
    w_model = st.selectbox("Inspect math, layer updates & raw tensors for", AVAILABLE, key="w_model")
    meta = MODEL_META[w_model]
    st.latex(meta["equation"])
    st.latex(SOFTMAX_EQ)
    if init_df is not None and w_model in init_df["Model"].values:
        st.caption(f"**Starting weights:** {init_df.set_index('Model').loc[w_model, 'Starting weights']}")

    if ws_df is not None and w_model in ws_df["Model"].values:
        sub_ws = ws_df[ws_df["Model"] == w_model].drop(columns="Model").copy()
        top_shift = sub_ws.sort_values("Mean |change|", ascending=False).head(20)
        shift_chart = alt.Chart(top_shift).mark_bar(cornerRadiusEnd=4, color=meta["color"]).encode(
            x=alt.X("Mean |change|:Q", title="Mean Absolute Weight Change |ΔW|"),
            y=alt.Y("Tensor:N", sort="-x", title=None),
            tooltip=["Tensor", "Shape", "Count", "Init mean", "Trained mean", "Mean |change|"],
        ).properties(title=f"{w_model} — Top 20 Layers That Changed Most During Training", height=360)
        st.altair_chart(dark_chart(shift_chart), width="stretch")
        with st.expander("View full starting vs trained weights table"):
            st.dataframe(sub_ws, width="stretch", height=300, hide_index=True)

    params = get_params(w_model)
    st.caption(f"Total loaded parameters: **{sum(a.size for a in params.values()):,}** across **{len(params)}** tensors.")
    tname = st.selectbox("Open a weight tensor to inspect its raw numbers", list(params.keys()))
    w = params[tname]
    w2 = w.reshape(w.shape[0], -1) if w.ndim > 0 else w.reshape(1, 1)
    st.write(
        f"**{tname}** · shape `{w.shape}`"
        + (f" *(showing first 100×32 slice of {w2.shape})*" if w2.shape[0] > 100 or w2.shape[1] > 32 else "")
    )
    st.dataframe(pd.DataFrame(w2[:100, :32]), width="stretch", height=240)
    if w.ndim == 4 and w.shape[1] == 3:
        st.write("**First 16 learned RGB convolution filters:**")
        flt = w[:16]
        flt = (flt - flt.min()) / (flt.max() - flt.min() + 1e-8)
        st.image([np.kron(x.transpose(1, 2, 0), np.ones((16, 16, 1))) for x in flt], width=64)
    st.download_button(
        "⬇️ Download tensor as CSV",
        pd.DataFrame(w2).to_csv(index=False),
        file_name=f"{w_model}_{tname}.csv",
    )
    if os.path.exists(asset("first_layer_filters.png")):
        with st.expander("View saved CustomCNN first-layer filters graphic"):
            st.image(asset("first_layer_filters.png"), caption="CustomCNN learned first-layer RGB filters", width="stretch")

# ===========================================================================
# TAB 5 — DATASET & 38-CLASS EXPLORER
# ===========================================================================
with tab_data:
    class_rows = []
    for idx, c in enumerate(CLASSES):
        crop, cond, is_h = split_label(c)
        class_rows.append({"ID": idx, "Crop": crop, "Condition": cond, "Type": "Healthy" if is_h else "Diseased", "Raw Label": c})
    cdf = pd.DataFrame(class_rows)

    dc1, dc2 = st.columns([1.25, 1.0], gap="large")
    with dc1:
        grp = cdf.groupby(["Crop", "Type"]).size().reset_index(name="Count")
        crop_chart = alt.Chart(grp).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Crop:N", sort=alt.EncodingSortField(field="Count", op="sum", order="descending"), title=None),
            x=alt.X("Count:Q", title="Number of Classes", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("Type:N", scale=alt.Scale(domain=["Healthy", "Diseased"], range=["#22C55E", "#F59E0B"])),
            tooltip=["Crop", "Type", "Count"],
        ).properties(title="Healthy vs Diseased Classes per Crop (14 Crops · 38 Classes)", height=360)
        st.altair_chart(dark_chart(crop_chart), width="stretch")

    with dc2:
        st.markdown("#### Explore All 38 Labels")
        crop_filter = st.selectbox("Filter by crop", ["All Crops"] + sorted(cdf["Crop"].unique().tolist()))
        q = st.text_input("Search disease or crop", placeholder="e.g. blight, tomato, rust")
        view_df = cdf.copy()
        if crop_filter != "All Crops":
            view_df = view_df[view_df["Crop"] == crop_filter]
        if q.strip():
            mask = view_df["Crop"].str.contains(q, case=False) | view_df["Condition"].str.contains(q, case=False)
            view_df = view_df[mask]
        st.dataframe(view_df[["ID", "Crop", "Condition", "Type"]], width="stretch", height=250, hide_index=True)

    if os.path.exists(asset("dataset_samples.png")):
        st.subheader("PlantVillage Dataset Samples")
        st.image(asset("dataset_samples.png"), caption="Representative studio-captured PlantVillage leaf images across diverse crops and conditions.", width="stretch")
