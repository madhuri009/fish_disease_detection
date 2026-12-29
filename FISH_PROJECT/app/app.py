"""Streamlit app. Run from the project root:  streamlit run app/app.py

The app only LOADS saved artifacts. It never trains anything.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `src` importable

import streamlit as st

from app import components as ui
from src.explainability import class_evidence_map, overlay_heatmap
from src.predict import FishDiseasePredictor, ModelNotTrainedError
from src.preprocessing import InvalidImageError, decode_image, validate_extension
from src.report_generator import generate_pdf_report

st.set_page_config(page_title="Fish Disease Screening", page_icon="🐟", layout="wide")
ui.load_css()
ui.render_header()


@st.cache_resource(show_spinner="Loading model...")
def get_predictor() -> FishDiseasePredictor:
    return FishDiseasePredictor()


try:
    predictor = get_predictor()
except ModelNotTrainedError as exc:
    ui.render_missing_model(str(exc))
    st.stop()
except Exception as exc:  # noqa: BLE001 - show any loading problem clearly
    st.error(f"Could not load the model: {exc}")
    st.stop()

with st.sidebar:
    st.subheader("Model info")
    st.write(f"Version: `{predictor.model_version}`")
    st.write(f"Classes: {len(predictor.class_names)}")
    for name in predictor.class_names:
        st.write(f"• {name}")
    st.caption(f"{predictor.metadata['cnn']['name']} is ImageNet-pretrained and used only as "
               "a feature extractor; it was not trained to diagnose fish diseases.")

upload = st.file_uploader("Upload a fish image", type=["jpg", "jpeg", "png", "webp"])
if upload is None:
    st.info("Upload a JPG, JPEG, PNG or WEBP image to begin.")
    st.stop()

# Validate the file and make sure it can be decoded ----------------------------
try:
    validate_extension(upload.name)
    image = decode_image(upload.getvalue())
except InvalidImageError as exc:
    st.error(f"Invalid image: {exc}")
    st.stop()

left, right = st.columns([1, 1.2])
with left:
    st.image(image, caption=f"{upload.name} ({image.size[0]}x{image.size[1]} px)",
             use_container_width=True)

if st.button("Run screening", type="primary") or st.session_state.get("last_file") == upload.file_id:
    st.session_state["last_file"] = upload.file_id
    with st.spinner("Analysing image..."):
        result = predictor.predict_pil(image)
    with right:
        ui.render_prediction(result)
        ui.render_warnings(result)
        st.subheader("Class scores")
        ui.render_probabilities(result)

    heatmap_img = None
    if st.checkbox("Show optional explanation heat-map"):
        cam = class_evidence_map(predictor, image, result["class_index"])
        heatmap_img = overlay_heatmap(image, cam)
        st.image(heatmap_img, caption="Class-evidence heat-map", width=360)
        st.caption("Limitations: this map comes from a linear surrogate of the "
                   "classifier, not the SVM decision itself. It is not proof of disease and may "
                   "highlight background or lighting.")

    pdf_bytes = generate_pdf_report(result, image, upload.name, heatmap_img)
    st.download_button("Download PDF report", data=pdf_bytes,
                       file_name="fish_screening_report.pdf", mime="application/pdf")
    st.caption(ui.DISCLAIMER)

