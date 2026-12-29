"""Reusable Streamlit UI pieces."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

DISCLAIMER = (
    "This tool gives an image-based preliminary screening only. It is not a confirmed "
    "veterinary diagnosis. Visual symptoms of different diseases overlap, so results must be "
    "verified by a qualified fish-health professional.")


def load_css() -> None:
    css_path = Path(__file__).with_name("styles.css")
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def render_header() -> None:
    st.markdown("<h1 class='main-title'>🐟 Fish Disease Screening</h1>", unsafe_allow_html=True)
    st.caption("Pipeline: image -> preprocessing -> pretrained CNN features -> selected SVM model")
    st.warning(DISCLAIMER)


def render_prediction(result: dict) -> None:
    st.markdown(
        f"<div class='result-card'><div class='result-label'>Predicted class</div>"
        f"<div class='result-value'>{result['class_name']}</div>"
        f"<div class='result-score'>Model score: {result['confidence']:.1%} "
        f"(SVM probability estimate, approximate)</div></div>", unsafe_allow_html=True)


def render_probabilities(result: dict) -> None:
    items = sorted(result["probabilities"].items(), key=lambda kv: -kv[1])
    for name, p in items:
        st.write(f"{name}")
        st.progress(min(max(p, 0.0), 1.0), text=f"{p:.1%}")


def render_warnings(result: dict) -> None:
    for w in result["warnings"]:
        st.warning(w)
    if not result["warnings"]:
        st.info("No automatic warning was raised, but this does not guarantee the result is "
                "correct or that the image resembles the training data.")


def render_missing_model(message: str) -> None:
    st.error("The trained model is not available yet.")
    st.code(message)
    st.markdown("Run training first, then restart the app:")
    st.code("python main.py train\npython main.py evaluate\nstreamlit run app/app.py", language="powershell")

