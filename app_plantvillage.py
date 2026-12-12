"""
Demo app: PlantVillage, 6 models compared (Custom CNN, VGG16, ResNet50, MobileNetV2, YOLOv3-Darknet53, YOLOv8-cls).

Setup:  pip install streamlit torch torchvision ultralytics pillow pandas numpy
Folder: unzip dl_project_plantvillage.zip so these sit next to this file:
        models/  class_names.json  results_table.csv  history.json  weights_summary.csv
        training_config.csv  init_sources.csv  (and the .png graphs)
Run:    streamlit run app_plantvillage.py
"""
import json, os
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

IMG = 128
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = (
    os.path.join(BASE_DIR, "project_generated_files")
    if os.path.exists(os.path.join(BASE_DIR, "project_generated_files", "class_names.json"))
    else BASE_DIR
)
asset = lambda *parts: os.path.join(DATA_DIR, *parts)
MODELS = ["CustomCNN", "VGG16", "ResNet50", "MobileNetV2", "YOLOv3-Darknet53", "YOLOv8-cls"]
CLASSES = json.load(open(asset("class_names.json")))
C2I = {c: i for i, c in enumerate(CLASSES)}
pretty = lambda s: s.replace("___", ": ").replace("_", " ")
TF = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
AVAILABLE = [m for m in MODELS if os.path.exists(asset("models", f"{m}.pt"))]

CONV = r"y_{i,j,k} = f\Big(\sum_{c}\sum_{u,v} W_{k,c,u,v}\, x_{c,i+u,j+v} + b_k\Big)"
EQUATIONS = {
    "CustomCNN": CONV + r"\quad \text{4 blocks: Conv3x3 + BatchNorm + ReLU + MaxPool}",
    "VGG16": CONV + r"\quad \text{13 stacked 3x3 conv + ReLU + MaxPool, then FC layers}",
    "ResNet50": r"y = F(x,\{W_i\}) + x \quad (F = \text{1x1 conv, 3x3 conv, 1x1 conv with BN + ReLU})",
    "MobileNetV2": r"y = x + \mathrm{PW}(\mathrm{DW}(\mathrm{PW}_{expand}(x))) \quad (\text{depthwise-separable conv, ReLU6})",
    "YOLOv3-Darknet53": r"y = x + F(x), \quad f(x)=\max(0.1x,\,x) \quad (\text{Darknet-53 residual blocks, LeakyReLU})",
    "YOLOv8-cls": r"f(x) = x\,\sigma(x) \quad (\text{SiLU in Conv+BN+SiLU and C2f blocks, then pooling + linear})",
}
SOFTMAX = r"\text{Output: } z = Wh + b,\quad p_c = \frac{e^{z_c}}{\sum_j e^{z_j}}"

@st.cache_resource
def get_model(name):
    path = asset("models", f"{name}.pt")
    if name == "YOLOv8-cls":
        from ultralytics import YOLO
        return YOLO(path)
    return torch.jit.load(path, map_location="cpu").eval()

def probs_for(name, img):
    m = get_model(name)
    if name == "YOLOv8-cls":
        r = m.predict(img, imgsz=IMG, verbose=False)[0]
        p = np.zeros(len(CLASSES)); raw = r.probs.data.cpu().numpy()
        for i, c in r.names.items(): p[C2I[c]] = raw[i]
        return p
    with torch.no_grad():
        return torch.softmax(m(TF(img).unsqueeze(0)).float(), 1)[0].numpy()

@st.cache_data
def get_params(name):
    m = get_model(name)
    mod = m.model if name == "YOLOv8-cls" else m
    return {n: p.detach().float().cpu().numpy() for n, p in mod.named_parameters()}

st.set_page_config(page_title="PlantVillage: 6 models compared", layout="wide")
st.title("PlantVillage: Custom CNN vs VGG16 vs ResNet50 vs MobileNetV2 vs YOLOv3 vs YOLOv8")
tab_pred, tab_w, tab_train = st.tabs(["Predict", "Model weights", "Training info"])

# ---------------------------------------------------------------- Predict
with tab_pred:
    up = st.file_uploader("Upload a leaf image (unknown data)", type=["jpg", "jpeg", "png"])
    if up is not None:
        img = Image.open(up).convert("RGB")
        c1, c2 = st.columns([1, 2])
        c1.image(img, caption="Input image", use_container_width=True)
        rows = []
        for n in AVAILABLE:
            p = probs_for(n, img); top = np.argsort(p)[::-1][:3]
            rows.append({"Model": n, "Prediction": pretty(CLASSES[top[0]]), "Confidence": round(float(p[top[0]]), 3),
                         "Top-3": ", ".join(f"{pretty(CLASSES[i])} ({p[i]:.2f})" for i in top)})
        df = pd.DataFrame(rows).set_index("Model")
        c2.dataframe(df, use_container_width=True)
        c2.bar_chart(df["Confidence"])
    else:
        st.info("Upload a leaf photo to see all models predict side by side.")

# ---------------------------------------------------------------- Weights
with tab_w:
    name = st.selectbox("Model", AVAILABLE)
    st.subheader(f"{name}: equation")
    st.latex(EQUATIONS[name]); st.latex(SOFTMAX)
    if os.path.exists(asset("init_sources.csv")):
        src = pd.read_csv(asset("init_sources.csv")).set_index("Model")["Starting weights"]
        if name in src.index: st.write(f"**Starting weights:** {src[name]}")

    params = get_params(name)
    st.caption(f"Total parameters: {sum(a.size for a in params.values()):,} in {len(params)} weight tensors")
    if os.path.exists(asset("weights_summary.csv")):
        ws = pd.read_csv(asset("weights_summary.csv")); ws = ws[ws["Model"] == name].drop(columns="Model")
        st.subheader("All weights (starting vs trained)"); st.dataframe(ws, use_container_width=True, height=300)
    else:
        st.dataframe(pd.DataFrame([{"Tensor": n, "Shape": str(a.shape), "Count": a.size,
                                    "Mean": round(float(a.mean()), 4), "Std": round(float(a.std()), 4)}
                                   for n, a in params.items()]), use_container_width=True, height=300)

    tname = st.selectbox("Open a weight tensor to see its actual numbers", list(params.keys()))
    w = params[tname]; w2 = w.reshape(w.shape[0], -1) if w.ndim > 0 else w.reshape(1, 1)
    st.write(f"**{tname}**, shape {w.shape}" + (f" (showing first 100 rows and 32 columns of {w2.shape})" if w2.shape[0] > 100 or w2.shape[1] > 32 else ""))
    st.dataframe(pd.DataFrame(w2[:100, :32]), use_container_width=True)
    if w.ndim == 4 and w.shape[1] == 3:
        st.write("Filters as images (first 16):")
        f = w[:16]; f = (f - f.min()) / (f.max() - f.min() + 1e-8)
        st.image([np.kron(x.transpose(1, 2, 0), np.ones((16, 16, 1))) for x in f], width=64)
    st.download_button("Download this weight as CSV", pd.DataFrame(w2).to_csv(index=False), file_name=f"{name}_{tname}.csv")

# ---------------------------------------------------------------- Training info
with tab_train:
    if os.path.exists(asset("training_config.csv")):
        st.subheader("Training settings"); st.table(pd.read_csv(asset("training_config.csv")).set_index("Setting"))
    if os.path.exists(asset("results_table.csv")):
        st.subheader("Test results (unseen images)")
        res = pd.read_csv(asset("results_table.csv")).set_index("Model"); st.table(res)
        st.bar_chart(res[["Accuracy", "Precision", "Recall", "F1"]])
    if os.path.exists(asset("history.json")):
        hist = json.load(open(asset("history.json"))); st.subheader("Per-epoch history")
        hk = st.selectbox("Model history", list(hist.keys()), key="hist")
        st.dataframe(pd.DataFrame(hist[hk]).rename_axis("epoch"), use_container_width=True)
        st.line_chart(pd.DataFrame({k: v["val_acc"] for k, v in hist.items()}))
    for f, cap in [("confusion_best.png", "Confusion matrix of the best model"), ("first_layer_filters.png", "Custom CNN first-layer filters"),
                   ("dataset_samples.png", "Dataset samples")]:
        fp = asset(f)
        if os.path.exists(fp): st.image(fp, caption=cap)
