"""Fruit Freshness: dark dashboard-style Streamlit app.

Pages: Try model (upload a photo), Model details (metrics and scorecard), About.
Run with:  streamlit run app/app.py
"""
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

# Make the project root importable when running `streamlit run app/app.py`
sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

from core.registry import get_module, list_modules
from core.weights import ensure_weights
from modules.freshness_classifier.explain import explain_state

MODE_NAMES = {
    "pipeline_v2": "Detector v2 + Classifier (recommended)",
    "pipeline": "Detector v1 + Classifier",
    "freshness": "Detector v1 only",
}
FRESH_HEX, ROTTEN_HEX = "#34d399", "#f87171"
FRESH_RGB, ROTTEN_RGB = (52, 211, 153), (248, 113, 113)
MAX_CARDS = 12
LOW_CONFIDENCE = 0.70
SHOW_EXPLANATIONS = True   # Grad-CAM heatmap under every fruit card (a little slower)

st.set_page_config(page_title="Fruit Freshness", page_icon="🍎", layout="wide")

st.markdown(
    """
<style>
.kpi {background:#111113;border:1px solid #26262b;border-radius:16px;padding:16px 18px;min-height:130px;}
.kpi-label {color:#9a9aa3;font-size:0.85rem;}
.kpi-value {font-size:2rem;font-weight:700;line-height:1.2;margin:4px 0 8px 0;}
.kpi-bar {height:8px;background:#26262b;border-radius:6px;overflow:hidden;margin-bottom:6px;}
.kpi-bar > div {height:100%;background:#4ade80;border-radius:6px;}
.kpi-sub {color:#7e7e88;font-size:0.75rem;}
.chips span {display:inline-block;background:#1c1c20;border:1px solid #2d2d33;border-radius:8px;
  padding:2px 8px;margin:0 4px 4px 0;font-size:0.75rem;color:#cfcfd6;}
.hdr {display:flex;align-items:center;gap:14px;margin:4px 0 18px 0;flex-wrap:wrap;}
.hdr-title {font-size:1.9rem;font-weight:700;}
.hdr-sub {color:#9a9aa3;}
.status {background:#34d399;color:#06251a;border-radius:999px;padding:3px 12px;font-weight:600;font-size:0.85rem;}
.legend-row {display:flex;justify-content:space-between;align-items:center;padding:6px 0;}
.dot {display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:10px;}
.pill {background:#1c1c20;border:1px solid #2d2d33;border-radius:10px;padding:3px 10px;font-size:0.9rem;}
.badge {color:white;padding:2px 10px;border-radius:12px;font-size:0.8rem;font-weight:600;}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- helpers
def stretch_image(image, caption=None):
    """st.image at full width, tolerant to Streamlit API changes."""
    try:
        st.image(image, caption=caption, use_container_width=True)
    except TypeError:
        st.image(image, caption=caption, width="stretch")


def show_table(frame):
    try:
        st.dataframe(frame, use_container_width=True, hide_index=True)
    except TypeError:
        st.dataframe(frame, width="stretch", hide_index=True)


def split_label(label):
    """'fresh-apple' -> ('fresh', 'Apple')"""
    state, _, fruit = label.partition("-")
    return state.lower(), fruit.replace("_", " ").title()


def badge(state):
    color = FRESH_HEX if state == "fresh" else ROTTEN_HEX
    return f'<span class="badge" style="background:{color}">{state.upper()}</span>'


def kpi_html(label, value, sub=None, bar=None, chips=None):
    html = f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
    if bar is not None:
        html += f'<div class="kpi-bar"><div style="width:{bar * 100:.0f}%"></div></div>'
    if chips:
        html += '<div class="chips">' + "".join(f"<span>{c}</span>" for c in chips) + "</div>"
    if sub:
        html += f'<div class="kpi-sub">{sub}</div>'
    return html + "</div>"


def legend_card(detections):
    rows = ""
    for label, count in Counter(d["label"] for d in (detections or [])).most_common():
        state, fruit = split_label(label)
        color = FRESH_HEX if state == "fresh" else ROTTEN_HEX
        rows += (
            f'<div class="legend-row"><span><span class="dot" style="background:{color}"></span>'
            f'<span class="pill">{state.title()} {fruit.lower()}</span></span><b>{count}</b></div>'
        )
    total = len(detections) if detections else 0
    return f'<div class="kpi"><div class="kpi-label">Items detected</div><div class="kpi-value">{total}</div>{rows}</div>'


def load_font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_tagged(image, detections, with_tags=True):
    """Draw coloured boxes with a label tag above each one (green = fresh, red = rotten)."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    line = max(2, canvas.width // 300)
    font = load_font(max(14, canvas.width // 55))
    for det in detections:
        state, fruit = split_label(det["label"])
        color = FRESH_RGB if state == "fresh" else ROTTEN_RGB
        x1, y1, x2, y2 = det["box"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        if not with_tags:
            continue
        text = f'{state.title()} {fruit.lower()} {det["confidence"]:.0%}'
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = right - left, bottom - top
        tag_top = max(0, y1 - text_h - 10)
        draw.rectangle([x1, tag_top, x1 + text_w + 14, tag_top + text_h + 10], fill=color)
        draw.text((x1 + 7, tag_top + 4), text, fill=(255, 255, 255), font=font)
    return canvas


@st.cache_resource(show_spinner="Loading models (the first start downloads the weights)...")
def load_model(name):
    ensure_weights()
    model = get_module(name)
    model.predict(Image.new("RGB", (640, 640)))   # warm-up so the first upload is not slow
    return model


def render_card(column, image, det, model):
    state, fruit = split_label(det["label"])
    with column.container(border=True):
        x1, y1, x2, y2 = (int(v) for v in det["box"])
        crop = image.crop((x1, y1, x2, y2))
        stretch_image(crop)
        st.markdown(f"**{fruit}** &nbsp; {badge(state)}", unsafe_allow_html=True)
        if "freshness_score" in det:
            st.markdown(f'Freshness score: **{det["freshness_score"]}/100**')
        st.progress(min(max(float(det["confidence"]), 0.0), 1.0), text=f'Confidence {det["confidence"]:.0%}')
        if det["confidence"] < LOW_CONFIDENCE:
            st.caption("⚠️ Low confidence, please verify.")
        if "detector_label" in det:
            _, detector_fruit = split_label(det["detector_label"])
            if detector_fruit != fruit:
                st.caption(f"⚠️ The two models disagree on the fruit type (detector: {detector_fruit}, classifier: {fruit}).")
        if det.get("fruit_uncertain"):
            guess = det["top_fruits"][0]
            st.caption(f"⚠️ Fruit type is uncertain (best guess: {guess[0]}, {guess[1]:.0%}).")
        if det.get("evaluated") is False:
            st.caption("ℹ️ This fruit type was not evaluated on held-out data.")
        if SHOW_EXPLANATIONS and hasattr(model, "classifier"):
            with st.expander("Why this result?"):
                stretch_image(explain_state(model.classifier, crop),
                              caption="Warm colours: regions that pushed the model towards its answer")


# ---------------------------------------------------------------- pages
def render_try(module_name):
    title = module_name.replace("_", "-")
    st.markdown(
        f'<div class="hdr"><span class="hdr-title">fruit-freshness-{title}</span>'
        f'<span class="status">Ready</span><span class="hdr-sub">Everything is ready to be used</span></div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(kpi_html("Fresh/rotten accuracy", "98.4%", bar=0.984, sub="Held-out split, not real-world"), unsafe_allow_html=True)
    k2.markdown(kpi_html("Detector mAP50", "0.963", bar=0.963, sub="Same-source test split"), unsafe_allow_html=True)
    time_slot = k3.empty()
    time_slot.markdown(kpi_html("Analysis time", "-", sub="Analyze an image to measure"), unsafe_allow_html=True)
    k4.markdown(kpi_html("Fruit types", "15", chips=["Apple", "Banana", "Mango", "+12 more"]), unsafe_allow_html=True)
    k5.markdown(kpi_html("Training images", "40,980", sub="Classifier data (Freshness44)"), unsafe_allow_html=True)

    st.markdown("### Try model")
    left, right = st.columns([3, 1.15], gap="medium")

    with right:
        with st.container(border=True):
            conf = st.slider("Confidence", 0.10, 0.90, 0.50, 0.05,
                             help="Detections the model is less sure about than this value are hidden.")
            show_tags = st.toggle("Show labels on image", value=True)
        items_slot = st.empty()

    with left:
        with st.container(border=True):
            top = st.columns([3, 1.2, 1.2])
            uploaded = top[0].file_uploader("Upload new image", type=["jpg", "jpeg", "png"])
            camera = st.camera_input("Take a photo") if st.checkbox("Use the camera instead") else None
            source = camera or uploaded
            if source is None:
                st.info("Upload a photo to see the results.")
                items_slot.markdown(legend_card(None), unsafe_allow_html=True)
                return

            image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")   # fixes rotated phone photos
            image.thumbnail((1280, 1280))
            with st.spinner("Analyzing..."):
                model = load_model(module_name)
                start = time.time()
                detections = model.predict(image, conf=conf)
                elapsed = time.time() - start

            result_image = draw_tagged(image, detections, with_tags=show_tags)
            buffer = io.BytesIO()
            result_image.save(buffer, format="PNG")
            top[1].download_button("⬇ Download image", buffer.getvalue(), "freshness_result.png", "image/png")
            show_json = top[2].toggle("See JSON")
            stretch_image(result_image)
            if show_json:
                st.json(json.loads(json.dumps(detections, default=str)))

            if not detections:
                st.warning("No fruit found. Try a clearer photo with good lighting, or lower the confidence. "
                           "Note: vegetables are not supported yet.")
            else:
                rotten = sum(1 for d in detections if d["label"].startswith("rotten"))
                total = len(detections)
                if rotten == 0:
                    st.success(f"All {total} fruit(s) look fresh.")
                elif rotten == total:
                    st.error(f"All {total} fruit(s) look rotten.")
                else:
                    st.warning(f"{rotten} of {total} fruits look rotten.")

    time_slot.markdown(
        kpi_html("Analysis time", f"{elapsed * 1000:.0f} ms", sub=f"{len(detections)} fruit(s) analyzed"),
        unsafe_allow_html=True,
    )
    items_slot.markdown(legend_card(detections), unsafe_allow_html=True)

    if not detections:
        return

    st.markdown("### Fruit by fruit")
    shown = sorted(detections, key=lambda d: -d["confidence"])[:MAX_CARDS]
    if len(detections) > MAX_CARDS:
        st.caption(f"Showing the {MAX_CARDS} most confident of {len(detections)} detections.")
    for start_idx in range(0, len(shown), 3):
        for column, det in zip(st.columns(3), shown[start_idx:start_idx + 3]):
            render_card(column, image, det, model)

    with st.expander("Technical details and downloads"):
        rows = []
        for det in detections:
            state, fruit = split_label(det["label"])
            row = {"Fruit": fruit, "State": state, "Confidence": f'{det["confidence"]:.0%}'}
            if "freshness_score" in det:
                row["Freshness score"] = det["freshness_score"]
            if "detector_label" in det:
                row["Detector said"] = det["detector_label"]
            if "detector_confidence" in det:
                row["Detector confidence"] = f'{det["detector_confidence"]:.0%}'
            rows.append(row)
        table = pd.DataFrame(rows)
        show_table(table)
        st.download_button("Download results (CSV)", table.to_csv(index=False).encode("utf-8"),
                           "freshness_results.csv", "text/csv")

    st.caption("AI estimate only. Do not use it as a food safety guarantee.")


def render_details():
    st.markdown("### Model details")
    st.caption("All numbers come from held-out splits of the training datasets, not from real-world photos.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Classifier (Freshness44, cleaned test split)**")
        show_table(pd.DataFrame({
            "Metric": ["Test images", "Fruit-type accuracy", "Fresh/rotten accuracy", "Fresh recall", "Rotten recall"],
            "Value": ["3,582", "98.5%", "98.4%", "98.1%", "98.8%"],
        }))
    with c2:
        st.markdown("**One-class fruit detector**")
        show_table(pd.DataFrame({
            "Metric": ["Precision", "Recall", "mAP50", "mAP50-95",
                       "False alarms, conf 0.25 (60 photos)", "False alarms, conf 0.50 (60 photos)"],
            "Value": ["0.947", "0.918", "0.963", "0.784", "3.3%", "0%"],
        }))
    st.warning("The detector numbers are probably optimistic: copies of the same photo may sit in both training "
               "and test data. Re-splitting by original image name is on the roadmap.")

    st.markdown("**Per-fruit results (classifier)**")
    show_table(pd.DataFrame({
        "Fruit": ["Apple", "Banana", "Grape", "Guava", "Jujube", "Lime", "Mango", "Orange", "Pomegranate", "Strawberry"],
        "Test images": [774, 715, 56, 255, 60, 106, 130, 764, 510, 212],
        "Fresh/rotten acc.": [0.952, 0.990, 0.982, 0.996, 0.967, 0.981, 1.000, 0.996, 0.992, 1.000],
        "Fruit-type acc.": [0.934, 1.000, 1.000, 0.992, 1.000, 1.000, 1.000, 0.997, 1.000, 1.000],
    }))
    st.info("Not evaluated: Kaki, Papaya, Peach, Pear and Watermelon. The model was trained on them, but no "
            "validation or test images were left after near-duplicate cleaning.")

    st.markdown("**Hand-checked hard photos** (right / partly right / wrong)")
    show_table(pd.DataFrame({
        "Photo": ["Rotting vegetables (not supported)", "Two moldy strawberries", "Half-eaten rotten apple",
                  "Grayscale apples", "Large pile of apples (~65)", "Portrait of a person",
                  "Pink 3D-printed vase", "Chocolate vase with tiny garnish"],
        "Detector v1": ["Wrong", "Wrong", "Partly", "Wrong", "Wrong", "Wrong", "Right", "Right"],
        "Pipeline": ["Wrong", "Partly", "Right", "Partly", "Wrong", "Wrong", "Right", "Right"],
        "Pipeline v2": ["Right", "Partly", "Right", "Partly", "Partly", "Right", "Right", "Right"],
    }))
    st.caption("Score: v1 = 2 right / 1 partly / 5 wrong, pipeline = 3 / 2 / 3, pipeline v2 = 5 / 3 / 0. "
               "A small qualitative check, not an accuracy number.")


def render_about():
    st.markdown("### About")
    st.markdown(
        """
**What it does.** Upload a photo of fruits. A detector finds every fruit, a classifier names it
(15 types) and judges whether it looks fresh or rotten. Each result comes with a freshness score and a heatmap
that shows where the model looked.

**How it works.** Photo, then detector (YOLOv8n, one class: fruit), then a crop of every fruit, then classifier
(MobileNetV3-Small). A box is dropped only when both models are unsure about it.

**Limitations**
- The classifier is closed-set: it always names one of its 15 fruits, so it only sees crops the detector approved.
- Vegetables are not supported yet.
- Most training photos are clean, so messy real-world scenes are harder.
- Kaki, Papaya, Peach, Pear and Watermelon were trained on but not evaluated.
- Freshness is judged from the visible surface only. This is not a food-safety tool.

**Credits.** Freshness44 (CC-BY-SA-4.0), two Roboflow fruit datasets (CC BY 4.0), COCO 2017 images without
fruit as negatives, YOLOv8 by Ultralytics (AGPL-3.0) and MobileNetV3 from torchvision.
"""
    )


# ---------------------------------------------------------------- layout
with st.sidebar:
    st.markdown("### 🍎 Fruit Freshness")
    st.caption("v2 · runs on CPU")
    page = st.radio("Navigation", ["🧪 Try model", "📊 Model details", "ℹ️ About"], label_visibility="collapsed")
    st.markdown("---")
    modules = list_modules()
    module_name = st.selectbox(
        "Analysis mode", modules,
        index=modules.index("pipeline_v2") if "pipeline_v2" in modules else 0,
        format_func=lambda m: MODE_NAMES.get(m, m),
    )
    st.caption("AI estimate only. Not a food-safety guarantee.")

if page.endswith("Try model"):
    render_try(module_name)
elif page.endswith("Model details"):
    render_details()
else:
    render_about()