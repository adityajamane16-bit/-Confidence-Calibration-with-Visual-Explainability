"""Streamlit dashboard: Adaptive & User-Controllable Model Confidence Calibration with Visual Explainability.

    streamlit run app.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import config
from data.preprocessing import square_resize
from utils.gradcam import GradCAM, overlay_heatmap, resize_normalize_cam
from utils.inference import METHOD_LABELS, METHODS, ArtifactsMissingError, Predictor
from utils.metrics import (area_under_risk_coverage, compute_all_metrics, confidence_and_correct,
                           coverage_risk_curve, reliability_bins, selective_metrics)
from utils import visualization as viz
from data.preprocessing import preprocess_pil

st.set_page_config(page_title="Confidence Calibration Lab", page_icon="🎯", layout="wide")

st.markdown("""
<style>
.stApp {background: radial-gradient(1200px 600px at 10% -10%, #12224a 0%, #0b1220 55%);}
section[data-testid="stSidebar"] {background:#0d1526; border-right:1px solid #1e293b;}
h1,h2,h3 {letter-spacing:-0.01em;}
.card {background:#111a2e; border:1px solid #1e2b47; border-radius:18px; padding:18px 20px; margin-bottom:12px;}
.card h4 {margin:0 0 6px 0; color:#94a3b8; font-weight:500; font-size:0.85rem; text-transform:uppercase; letter-spacing:.06em;}
.kpi {font-size:1.9rem; font-weight:700; color:#22d3ee; line-height:1.1;}
.sub {color:#94a3b8; font-size:.85rem;}
.pill {display:inline-block; padding:8px 18px; border-radius:999px; font-weight:700; font-size:1.05rem;}
.pill-ok {background:rgba(16,185,129,.15); color:#34d399; border:1px solid #10b981;}
.pill-warn {background:rgba(245,158,11,.15); color:#fbbf24; border:1px solid #f59e0b;}
.flow {display:flex; flex-wrap:wrap; gap:8px; align-items:stretch;}
.step {flex:1 1 150px; background:#111a2e; border:1px solid #1e2b47; border-radius:14px; padding:12px 14px; position:relative;}
.step b {color:#22d3ee;} .step span {color:#94a3b8; font-size:.8rem;}
.arrow {align-self:center; color:#3b82f6; font-size:1.4rem;}
div[data-testid="stMetric"] {background:#111a2e; border:1px solid #1e2b47; border-radius:16px; padding:12px 16px;}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- loading
def _mtime(p):
    return p.stat().st_mtime if p.exists() else 0


@st.cache_resource(show_spinner="Loading trained model and calibration parameters...")
def load_predictor(_stamp):
    return Predictor()


@st.cache_data(show_spinner=False)
def load_eval(_stamp):
    d = np.load(config.PREDICTIONS_PATH)
    return d["test_logits"].astype(np.float64), d["test_labels"], str(d["checkpoint_sha256"])


@st.cache_data(show_spinner=False)
def test_probs(_stamp, _calib_stamp):
    pred = load_predictor((_mtime(config.MODEL_PATH), _mtime(config.CALIB_PARAMS_PATH)))
    logits, labels, _ = load_eval(_stamp)
    return pred.suite.probs(logits)


@st.cache_resource(show_spinner=False)
def load_test_images():
    try:
        from data.dataset_loader import load_cifar10_arrays
        _, _, xte, yte = load_cifar10_arrays(download=False)
        return xte, yte
    except Exception:
        return None


def fmt(v, d=4):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


missing = [p for p in (config.MODEL_PATH, config.CALIB_PARAMS_PATH, config.PREDICTIONS_PATH, config.METRICS_PATH) if not p.exists()]
if missing:
    st.title("🎯 Confidence Calibration Lab")
    st.error("Trained artifacts are missing, so nothing can be shown (no fake results are displayed).")
    st.code("python -m training.train --epochs 30\npython -m training.evaluate\nstreamlit run app.py", language="bash")
    st.caption("Missing: " + ", ".join(str(p.relative_to(config.ROOT)) for p in missing))
    st.stop()

predictor = load_predictor((_mtime(config.MODEL_PATH), _mtime(config.CALIB_PARAMS_PATH)))
pred_stamp = _mtime(config.PREDICTIONS_PATH)
logits_test, labels_test, cache_sha = load_eval(pred_stamp)
probs_test = test_probs(pred_stamp, _mtime(config.CALIB_PARAMS_PATH))
saved = json.loads(config.METRICS_PATH.read_text())
n_bins_default = saved.get("n_bins", config.N_BINS)
metrics = {m: compute_all_metrics(probs_test[m], labels_test, n_bins_default) for m in METHODS}
conf_corr = {m: confidence_and_correct(probs_test[m], labels_test) for m in METHODS}

# ----------------------------------------------------------------------------- sidebar
st.sidebar.markdown("## 🎯 Calibration Lab")
PAGES = ["Dashboard Overview", "Image Prediction", "Calibration Analytics", "Risk Control", "Visual Explainability"]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
decision = st.sidebar.selectbox("Confidence used for decisions", METHODS, index=2, format_func=lambda m: METHOD_LABELS[m])
st.sidebar.caption(f"Device: **{predictor.device}** · ResNet-18 width {predictor.checkpoint['width']}")
if not predictor.calibration_matches_checkpoint or cache_sha != predictor.checkpoint_sha256:
    st.sidebar.error("Calibration/cache were produced by a different checkpoint. Re-run `python -m training.evaluate`.")
st.session_state.setdefault("threshold", 0.80)


def threshold_slider(key: str) -> float:
    def sync():
        st.session_state["threshold"] = st.session_state[key]
    return st.slider("Confidence threshold", 0.0, 1.0, st.session_state["threshold"], 0.01, key=key, on_change=sync,
                     help="Predictions with calibrated confidence >= threshold are ACCEPTED. Does not change any model or calibration parameter.")


def status_pill(conf: float, thr: float) -> str:
    if conf >= thr:
        return '<span class="pill pill-ok">✅ ACCEPTED</span>'
    return '<span class="pill pill-warn">⚠️ LOW CONFIDENCE - NEEDS REVIEW</span>'


def kpi(title, value, sub=""):
    st.markdown(f'<div class="card"><h4>{title}</h4><div class="kpi">{value}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def image_source(key: str):
    """Upload widget (+ optional CIFAR-10 test image). Returns (PIL image | None, caption)."""
    up = st.file_uploader("Upload an image (PNG/JPG/WEBP)", type=["png", "jpg", "jpeg", "webp", "bmp"], key=f"up_{key}")
    data = load_test_images()
    sample = None
    if data is not None:
        with st.expander("…or try an image from the CIFAR-10 test set"):
            i = st.number_input("Test image index", 0, len(data[0]) - 1, 0, key=f"idx_{key}")
            sample = (Image.fromarray(data[0][int(i)]), f"CIFAR-10 test #{int(i)} (true class: {config.CLASS_NAMES[int(data[1][int(i)])]})")
    if up is not None:
        try:
            return Image.open(up).convert("RGB"), up.name
        except Exception as e:
            st.error(f"Could not read that image: {e}")
            return None, ""
    return sample if sample else (None, "")


# ----------------------------------------------------------------------------- pages
def page_overview():
    st.title("Adaptive & User-Controllable Confidence Calibration")
    st.caption("ResNet-18 · CIFAR-10 · Temperature Scaling · Adaptive class-wise Temperature Scaling · Grad-CAM")
    ck = predictor.checkpoint["meta"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="card"><h4>Dataset</h4>', unsafe_allow_html=True)
        st.write(f"**CIFAR-10** · 10 classes · 32×32 RGB  \n{', '.join(config.CLASS_NAMES)}")
        st.dataframe(pd.DataFrame({"split": ["train", "validation", "calibration", "test"],
                                   "samples": [saved["split_sizes"][k] for k in ("train", "val", "cal", "test")],
                                   "used for": ["CNN weights", "curves / checkpoint selection", "fit calibrators only", "final evaluation only"]}),
                     hide_index=True, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="card"><h4>Model</h4>', unsafe_allow_html=True)
        st.write(f"**ResNet-18 (CIFAR variant)** · width {predictor.checkpoint['width']} · **{ck['parameters']:,}** parameters  \n"
                 f"Trained {ck.get('epochs_planned')} epochs ({ck['optimizer']}, batch {ck['batch_size']}, seed {ck['seed']}) on `{ck['trained_on_device']}` · "
                 f"best val accuracy **{ck['val_acc']:.4f}** (epoch {ck['epoch']})  \n"
                 f"Global temperature **T = {predictor.suite.ts.temperature:.4f}** · checkpoint `{predictor.checkpoint_sha256[:12]}`")
        st.markdown("</div>", unsafe_allow_html=True)

    st.subheader(f"Test-set metrics · {METHOD_LABELS[decision]}")
    cols = st.columns(4)
    base = metrics["uncalibrated"]
    for col, (k, name, inv) in zip(cols, [("accuracy", "Accuracy", "normal"), ("ece", "ECE", "inverse"), ("brier", "Brier score", "inverse"), ("nll", "NLL", "inverse")]):
        v = metrics[decision][k]
        col.metric(name, f"{v * 100:.2f}%" if k == "accuracy" else f"{v:.4f}",
                   None if decision == "uncalibrated" else f"{v - base[k]:+.4f} vs uncalibrated", delta_color=inv)
    df = pd.DataFrame({METHOD_LABELS[m]: metrics[m] for m in METHODS}).T[["accuracy", "ece", "mce", "brier", "nll"]]
    df.columns = ["Accuracy", "ECE", "MCE", "Brier", "NLL"]
    st.dataframe(df.style.format("{:.4f}").highlight_min(subset=["ECE", "MCE", "Brier", "NLL"], color="#0e4f5c"), width="stretch")
    drift = max(abs(metrics[m][k] - saved["test"][m][k]) for m in METHODS for k in ("accuracy", "ece", "mce", "brier", "nll"))
    st.caption(f"Recomputed live from stored test logits; max difference to results/metrics.json = {drift:.2e}" + (" ✓" if drift < 1e-5 else " ⚠️ re-run evaluation"))

    st.subheader("Workflow")
    steps = [("CIFAR-10", "50k train / 10k test"), ("Split", "40k train · 5k val · 5k calibration"), ("Train CNN", "ResNet-18, cross-entropy"),
             ("Logits", "raw network outputs"), ("Calibrate", "TS + adaptive class-wise (calibration split)"),
             ("Threshold", "accept / needs review"), ("Explain", "Grad-CAM")]
    html = '<div class="flow">' + '<div class="arrow">➜</div>'.join(f'<div class="step"><b>{a}</b><br><span>{b}</span></div>' for a, b in steps) + "</div>"
    st.markdown(html, unsafe_allow_html=True)
    hist = pd.read_csv(config.HISTORY_PATH) if config.HISTORY_PATH.exists() else None
    if hist is not None:
        st.subheader("Training history")
        st.plotly_chart(viz.training_curves_figure(hist), width="stretch")


def page_predict():
    st.title("Image Prediction")
    img, cap = image_source("pred")
    thr = threshold_slider("thr_pred")
    if img is None:
        st.info("Upload an image to run the real model. The model only knows the 10 CIFAR-10 classes, so it will always pick one of them.")
        return
    p = predictor.predict_image(img)
    left, right = st.columns([1, 1.4])
    with left:
        st.image(img, caption=cap, width="stretch")
        with st.expander("What the model actually sees (32×32)"):
            st.image(square_resize(img).resize((256, 256), Image.Resampling.NEAREST))
    with right:
        conf = p.confidence(decision)
        st.markdown(f'<div class="card"><h4>Predicted class</h4><div class="kpi">{p.pred_class}</div>'
                    f'<div style="margin-top:10px">{status_pill(conf, thr)}</div>'
                    f'<div class="sub" style="margin-top:8px">Decision uses {METHOD_LABELS[decision]} confidence {conf:.1%} vs threshold {thr:.2f}</div></div>', unsafe_allow_html=True)
        c = st.columns(3)
        for col, m in zip(c, METHODS):
            col.metric(METHOD_LABELS[m], f"{p.confidence(m):.1%}", None if m == "uncalibrated" else f"{(p.confidence(m) - p.confidence('uncalibrated')) * 100:+.2f} pts")
        st.caption(f"Temperatures: global T = {p.temperatures['global']:.3f} · class-wise T for '{p.pred_class}' = {p.temperatures['class']:.3f}")
    st.subheader("Top-5 predictions")
    order = np.argsort(-p.probs[decision])[:5]
    tab = pd.DataFrame({"Class": [config.CLASS_NAMES[i] for i in order], **{METHOD_LABELS[m]: [p.probs[m][i] for i in order] for m in METHODS}})
    st.dataframe(tab.style.format({METHOD_LABELS[m]: "{:.2%}" for m in METHODS}), hide_index=True, width="stretch")
    fig = go.Figure(go.Bar(x=[p.probs[decision][i] for i in order][::-1], y=[config.CLASS_NAMES[i] for i in order][::-1], orientation="h", marker_color=viz.COLORS[decision]))
    fig.add_vline(x=thr, line_dash="dash", line_color="#fbbf24", annotation_text="threshold")
    fig.update_xaxes(range=[0, 1], title=f"{METHOD_LABELS[decision]} probability")
    st.plotly_chart(viz._style(fig, "", 300), width="stretch")


def page_calibration():
    st.title("Calibration Analytics")
    nb = st.slider("Reliability-diagram bins", 5, 30, n_bins_default, 1)
    m_bins = {m: compute_all_metrics(probs_test[m], labels_test, nb) for m in METHODS}
    cols = st.columns(3)
    for col, m in zip(cols, METHODS):
        col.plotly_chart(viz.reliability_figure(*conf_corr[m][:2], m, nb, m_bins[m]["ece"]), width="stretch")
    st.subheader("Metrics comparison (test set)")
    df = pd.DataFrame({METHOD_LABELS[m]: m_bins[m] for m in METHODS}).T[["accuracy", "ece", "mce", "brier", "nll", "mean_confidence"]]
    df.columns = ["Accuracy", "ECE", "MCE", "Brier", "NLL", "Mean confidence"]
    st.dataframe(df.style.format("{:.4f}").highlight_min(subset=["ECE", "MCE", "Brier", "NLL"], color="#0e4f5c"), width="stretch")
    r1 = st.columns(4)
    for col, (k, t, pct) in zip(r1, [("accuracy", "Accuracy (%)", True), ("ece", "ECE ↓", False), ("brier", "Brier ↓", False), ("nll", "NLL ↓", False)]):
        col.plotly_chart(viz.metric_bar_figure(m_bins, k, t, pct), width="stretch")
    st.plotly_chart(viz.confidence_hist_figure({m: conf_corr[m][0] for m in METHODS}), width="stretch")
    st.subheader("Fitted temperatures (calibration split only)")
    rep = pd.DataFrame(predictor.suite.adaptive.class_report)
    rep.insert(1, "class", [config.CLASS_NAMES[i] for i in rep["class_index"]])
    rep = rep[["class", "n_samples", "accuracy", "t_class_estimate", "bootstrap_std_log_t", "blend_weight", "temperature", "fallback_to_global"]]
    rep.columns = ["Class (predicted)", "Cal. samples", "Cal. accuracy", "T̂ class (shrunk)", "Bootstrap std(log T)", "Blend weight", "Final T_k", "Fallback"]
    st.dataframe(rep, hide_index=True, width="stretch")
    st.caption(f"Global temperature T = {predictor.suite.ts.temperature:.4f}. Adaptive hyper-parameters: {predictor.suite.adaptive.to_dict()['config']}")


def page_risk():
    st.title("Risk Control")
    thr = threshold_slider("thr_risk")
    conf, corr = conf_corr[decision]
    s = selective_metrics(conf, corr, thr)
    c = st.columns(4)
    c[0].metric("Coverage", f"{s['coverage']:.2%}")
    c[1].metric("Selective risk", "n/a" if np.isnan(s["selective_risk"]) else f"{s['selective_risk']:.2%}")
    c[2].metric("Accuracy (accepted)", "n/a" if np.isnan(s["accuracy_accepted"]) else f"{s['accuracy_accepted']:.2%}")
    c[3].metric("Accepted / Rejected", f"{s['accepted']:,} / {s['rejected']:,}")
    st.caption(f"Using {METHOD_LABELS[decision]} confidence on {len(conf):,} test images · accuracy of the rejected predictions: "
               + ("n/a" if np.isnan(s["accuracy_rejected"]) else f"{s['accuracy_rejected']:.2%}"))
    curves = {m: coverage_risk_curve(*conf_corr[m]) for m in METHODS}
    markers = {}
    for m in METHODS:
        sm = selective_metrics(*conf_corr[m], thr)
        markers[m] = (sm["coverage"], sm["selective_risk"])
    st.plotly_chart(viz.coverage_risk_figure(curves, markers), width="stretch")
    rows = []
    for m in METHODS:
        sm = selective_metrics(*conf_corr[m], thr)
        rows.append({"Method": METHOD_LABELS[m], "Coverage": sm["coverage"], "Selective risk": sm["selective_risk"], "Accepted": sm["accepted"],
                     "Rejected": sm["rejected"], "AURC (all thresholds)": area_under_risk_coverage(*conf_corr[m])})
    st.dataframe(pd.DataFrame(rows).style.format({"Coverage": "{:.2%}", "Selective risk": "{:.2%}", "AURC (all thresholds)": "{:.4f}"}), hide_index=True, width="stretch")
    st.info("The same threshold means different things under different calibrators: a calibrated 0.90 should be right about 90% of the time. "
            "AURC is identical across methods when calibration only rescales confidence monotonically; class-wise scaling can change the ranking.")


def page_gradcam():
    st.title("Visual Explainability · Grad-CAM")
    img, cap = image_source("cam")
    if img is None:
        st.info("Upload an image to compute a Grad-CAM heatmap from the trained network's gradients and feature maps.")
        return
    x = preprocess_pil(img)
    p = predictor.predict_tensor(x)
    target = st.selectbox("Explain class", ["Predicted class"] + config.CLASS_NAMES)
    idx = None if target == "Predicted class" else config.CLASS_NAMES.index(target)
    with GradCAM(predictor.model) as cam_engine:
        cam, cls, _ = cam_engine(x.to(predictor.device), idx)
    disp = img.copy()
    disp.thumbnail((512, 512))
    disp_arr = np.asarray(disp.convert("RGB"))
    cam01 = resize_normalize_cam(cam, disp_arr.shape[:2])
    heat, overlay = overlay_heatmap(disp_arr, cam01)
    a, b, c = st.columns(3)
    a.image(disp_arr, caption="Original", width="stretch")
    b.image(heat, caption=f"Grad-CAM heatmap · class: {config.CLASS_NAMES[cls]}", width="stretch")
    c.image(overlay, caption="Overlay", width="stretch")
    thr = st.session_state["threshold"]
    cc = st.columns(4)
    cc[0].metric("Predicted class", p.pred_class)
    for col, m in zip(cc[1:], METHODS):
        col.metric(METHOD_LABELS[m], f"{p.confidence(m):.1%}")
    st.markdown(status_pill(p.confidence(decision), thr), unsafe_allow_html=True)
    if cam.max() <= 0:
        st.warning("The class-activation map is empty for this class (no positive evidence in the last feature maps).")
    st.caption("Heatmap = ReLU(Σ_k mean(∂score/∂A_k) · A_k) on the last residual block (4×4 maps), upsampled bilinearly. "
               "Warm colours mark regions that increased the explained class score.")


{"Dashboard Overview": page_overview, "Image Prediction": page_predict, "Calibration Analytics": page_calibration,
 "Risk Control": page_risk, "Visual Explainability": page_gradcam}[page]()
