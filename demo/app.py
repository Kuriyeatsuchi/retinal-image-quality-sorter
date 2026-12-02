"""
Streamlit demo: upload a retinal photo, get the quality check and a DR grade.

Run locally:
    pip install -r demo/requirements.txt
    streamlit run demo/app.py

RESEARCH / EDUCATION ONLY - not a medical device.
"""

import os
import sys

import cv2
import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "grading"))

import quality  # noqa: E402
from features import FeatureExtractor  # noqa: E402
from pipeline import (DEFAULT_GRADER, DISCLAIMER, GRADE_NAMES, load_grader,  # noqa: E402
                      referable_probability, thresholds_from)

EXAMPLES = {
    "Gradeable photo": "gradeable.jpg",
    "Blurry photo": "ungradeable_blurry.jpg",
    "Dark photo": "ungradeable_too_dark.jpg",
}


@st.cache_resource
def load_model():
    model, _, settings = load_grader(DEFAULT_GRADER)
    return model, settings


@st.cache_resource
def load_extractor():
    return FeatureExtractor()


def read_upload(upload):
    data = np.frombuffer(upload.getvalue(), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def show_quality(m, thresholds):
    checks = [
        ("Brightness", m.brightness, f"{thresholds.min_brightness:g}–{thresholds.max_brightness:g}",
         thresholds.min_brightness <= m.brightness <= thresholds.max_brightness, "{:.0f}"),
        ("Contrast", m.contrast, f"≥ {thresholds.min_contrast:g}",
         m.contrast >= thresholds.min_contrast, "{:.3f}"),
        ("Retina diameter (px)", m.diameter_px, f"≥ {thresholds.min_diameter_px:g}",
         m.diameter_px >= thresholds.min_diameter_px, "{:.0f}"),
        ("Sharpness", m.sharpness, f"≥ {thresholds.min_sharpness:g}",
         m.sharpness >= thresholds.min_sharpness, "{:.1f}"),
    ]
    st.table({
        "Check": [c[0] for c in checks],
        "Measured": [c[4].format(c[1]) for c in checks],
        "Required": [c[2] for c in checks],
        "": ["✅" if c[3] else "❌" for c in checks],
    })


def main():
    st.set_page_config(page_title="Retinal photo quality & DR grade", page_icon="👁️")
    st.title("Retinal photo quality check & DR grade")
    st.warning(DISCLAIMER)

    with st.sidebar:
        st.header("Quality thresholds")
        st.caption("Defaults are tuned for the shared model's training photos (DeepDRiD). "
                   "Each new camera should be calibrated with evaluate_sorter.py --tune.")
        model, settings = load_model()
        d = thresholds_from(settings, {})
        thresholds = quality.Thresholds(
            min_brightness=st.slider("Minimum brightness", 0, 255, int(d.min_brightness)),
            max_brightness=st.slider("Maximum brightness", 0, 256, int(d.max_brightness)),
            min_contrast=st.slider("Minimum contrast", 0.0, 0.2, float(d.min_contrast), 0.005),
            min_diameter_px=st.slider("Minimum retina diameter (px)", 0, 2000, int(d.min_diameter_px), 50),
            min_sharpness=st.slider("Minimum sharpness", 0.0, 60.0, float(d.min_sharpness), 0.5),
        )
        st.header("Referral")
        refer_at = st.slider("Refer when P(grade 2 or higher) is at least", 0.0, 1.0,
                             float(settings.get("referral_threshold", 0.5)), 0.01)

    source = st.radio("Photo", ["Upload a photo", *EXAMPLES], horizontal=True)
    if source == "Upload a photo":
        upload = st.file_uploader("Fundus photo", type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"])
        if upload is None:
            st.info("Upload a retinal fundus photo, or pick one of the examples above.")
            return
        image = read_upload(upload)
    else:
        image = cv2.imread(os.path.join(ROOT, "examples", EXAMPLES[source]))
    if image is None:
        st.error("This file could not be read as an image.")
        return

    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    st.subheader("1. Quality check")
    m = quality.measure(image)
    ok, reason = quality.decide(m, thresholds)
    if not m.retina_found:
        st.error("No retina detected. Is this a fundus photo?")
        return
    show_quality(m, thresholds)
    if not ok:
        st.error(f"Ungradeable: {reason}. In a clinic, this patient would be re-imaged.")
        return
    st.success("Gradeable: passed all checks.")

    st.subheader("2. Diabetic retinopathy grade")
    with st.spinner("Loading the model (the first run downloads 45 MB of ResNet18 weights)..."):
        extractor = load_extractor()
    proba = model.predict_proba(extractor(image)[None])[0]
    grade = int(proba.argmax())
    p_refer = referable_probability(proba)
    left, right = st.columns(2)
    left.metric("Most likely grade", f"{grade}: {GRADE_NAMES[grade]}")
    right.metric("P(grade 2 or higher)", f"{p_refer:.2f}",
                 "refer" if p_refer >= refer_at else "no referral", delta_color="off")
    st.caption("Probabilities are model scores, not calibrated chances: the model is trained "
               "with balanced class weights.")
    st.bar_chart({"Probability": dict(zip(GRADE_NAMES, proba.round(3)))})
    st.caption("This demo grader was trained on DeepDRiD photos (screening programmes in China; "
               "CC BY-SA 4.0). On photos from other cameras it can be much less accurate: see "
               "\"Does it work on another hospital's photos?\" in the README.")


if __name__ == "__main__":
    main()
