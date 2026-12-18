import io
import sys
import time
from pathlib import Path

# Make the project root importable when running `streamlit run app/streamlit_app.py`
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from core.registry import get_module, list_modules
from core.utils import draw_detections, summarize
from modules.freshness_classifier.explain import explain_state

MODE_NAMES = {
    "pipeline": "Detector + Classifier",
    "pipeline_v2": "New detector + Classifier (recommended)",
    "freshness": "Detector only",
}
MAX_CARDS = 12
LOW_CONFIDENCE = 0.70
SHOW_EXPLANATIONS = True   # Grad-CAM heatmap under every fruit card (a little slower)

st.set_page_config(page_title="Fruit Freshness Detector", page_icon="🍎", layout="wide")


@st.cache_resource
def load_model(name):
    model = get_module(name)
    model.predict(Image.new("RGB", (640, 640)))   # warm-up so the first upload is not slow
    return model


def split_label(label):
    """'fresh-apple' -> ('fresh', 'Apple')"""
    state, _, fruit = label.partition("-")
    return state.lower(), fruit.replace("_", " ").title()


def badge(state):
    color = "#1f9d55" if state == "fresh" else "#d64545"
    return (f'<span style="background:{color};color:white;padding:2px 10px;'
            f'border-radius:12px;font-size:0.85rem;font-weight:600">{state.upper()}</span>')


def render_card(column, image, det):
    state, fruit = split_label(det["label"])
    with column.container(border=True):
        x1, y1, x2, y2 = (int(v) for v in det["box"])
        st.image(image.crop((x1, y1, x2, y2)), use_container_width=True)
        st.markdown(f"**{fruit}** &nbsp; {badge(state)}", unsafe_allow_html=True)
        if "freshness_score" in det:
            st.markdown(f'Freshness score: **{det["freshness_score"]}/100**')
        st.progress(min(max(float(det["confidence"]), 0.0), 1.0),
                    text=f'Confidence {det["confidence"]:.0%}')
        if det["confidence"] < LOW_CONFIDENCE:
            st.caption("⚠️ Low confidence, please verify.")
        if "detector_label" in det:
            _, detector_fruit = split_label(det["detector_label"])
            if detector_fruit != fruit:
                st.caption(f"⚠️ The two models disagree on the fruit type "
                           f"(detector: {detector_fruit}, classifier: {fruit}).")
        if det.get("fruit_uncertain"):
            guess = det["top_fruits"][0]
            st.caption(f"⚠️ Fruit type is uncertain (best guess: {guess[0]}, {guess[1]:.0%}).")
        if det.get("evaluated") is False:
            st.caption("ℹ️ This fruit type was not evaluated on held-out data.")
        if SHOW_EXPLANATIONS and hasattr(model, "classifier"):
            with st.expander("Why this result?"):
                st.image(explain_state(model.classifier, image.crop((x1, y1, x2, y2))),
                         caption="Warm colours: regions that pushed the model towards its answer",
                         use_container_width=True)


st.title("🍎 Fruit Freshness Detector")
st.caption("Upload a photo of fruits and the AI will tell you whether each one looks fresh or rotten.")

with st.sidebar:
    st.header("Settings")
    modules = list_modules()
    module_name = st.selectbox(
        "Analysis mode", modules,
        index=modules.index("pipeline_v2") if "pipeline_v2" in modules else 0,
        format_func=lambda m: MODE_NAMES.get(m, m),
    )
    with st.expander("Advanced settings"):
        conf = st.slider(
            "Minimum detection confidence", 0.10, 0.90, 0.50, 0.05,
            help="Detections the model is less sure about than this value are hidden. "
                 "Higher = fewer false alarms, but some real fruits may be missed.",
        )
    st.markdown("---")
    st.markdown(
        "**What it supports**\n\n"
        "- Detector: apple, banana, grape, guava, jujube, orange, pomegranate, strawberry\n"
        "- Classifier: 15 fruit types (Kaki, Papaya, Peach, Pear and Watermelon were not "
        "evaluated on held-out data)\n"
        "- This is an AI estimate, not a food safety guarantee"
    )

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
camera = st.camera_input("Take a photo") if st.checkbox("Use the camera instead") else None
source = camera or uploaded
if source is None:
    st.info("Upload a photo to get started.")
    st.stop()

image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")   # fixes rotated phone photos
image.thumbnail((1280, 1280))

with st.spinner("Analyzing..."):
    model = load_model(module_name)
    start = time.time()
    detections = model.predict(image, conf=conf)
    elapsed = time.time() - start

summary = summarize(detections)
result_image = draw_detections(image, detections)

if not detections:
        st.warning("No fruit found. Try a clearer photo with good lighting, or lower the minimum "
               "detection confidence in the advanced settings. Note: vegetables are not supported yet.")
else:
    total, rotten = summary["total"], summary["rotten"]
    if rotten == 0:
        st.success(f"All {total} fruit(s) look fresh.")
    elif rotten == total:
        st.error(f"All {total} fruit(s) look rotten.")
    else:
        st.warning(f"{rotten} of {total} fruits look rotten.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fruits found", total)
    m2.metric("Fresh", summary["fresh"])
    m3.metric("Rotten", rotten)
    m4.metric("Analysis time", f"{elapsed:.2f} s")

left, right = st.columns(2)
left.image(image, caption="Original", use_container_width=True)
right.image(result_image, caption="Result", use_container_width=True)

if detections:
    st.subheader("Fruit by fruit")
    shown = sorted(detections, key=lambda d: -d["confidence"])[:MAX_CARDS]
    if len(detections) > MAX_CARDS:
        st.caption(f"Showing the {MAX_CARDS} most confident of {len(detections)} detections.")
    for start_idx in range(0, len(shown), 3):
        for column, det in zip(st.columns(3), shown[start_idx:start_idx + 3]):
            render_card(column, image, det)

    with st.expander("Technical details and downloads"):
        rows = []
        for det in detections:
            state, fruit = split_label(det["label"])
            row = {"Fruit": fruit, "State": state, "Confidence": f'{det["confidence"]:.0%}'}
            if "detector_label" in det:
                row["Detector said"] = det["detector_label"]
                row["Detector confidence"] = f'{det["detector_confidence"]:.0%}'
            if "detector_confidence" in det and "detector_label" not in det:
                row["Detector confidence"] = f'{det["detector_confidence"]:.0%}'
            rows.append(row)
        table = pd.DataFrame(rows)
        st.dataframe(table, use_container_width=True)

        buffer = io.BytesIO()
        result_image.save(buffer, format="PNG")
        d1, d2 = st.columns(2)
        d1.download_button("Download annotated image", buffer.getvalue(),
                           "freshness_result.png", "image/png")
        d2.download_button("Download results (CSV)", table.to_csv(index=False).encode("utf-8"),
                           "freshness_results.csv", "text/csv")

st.caption("AI estimate only. Do not use it as a food safety guarantee.")