import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

import quality
from conftest import ROOT, make_retina
from features import crop_to_retina
from pipeline import DEFAULT_GRADER, load_grader, referable_probability, thresholds_from


def test_shared_model_carries_its_settings():
    model, names, settings = load_grader(DEFAULT_GRADER)
    assert names[2] == "Moderate"
    assert 0 < settings["referral_threshold"] < 1
    assert settings["quality_thresholds"]["min_sharpness"] > quality.Thresholds().min_sharpness


def test_thresholds_layering():
    settings = {"quality_thresholds": {"min_sharpness": 25.0, "min_brightness": 60}}
    t = thresholds_from(settings, {"min_brightness": 40, "min_contrast": None})
    assert t.min_sharpness == 25.0          # from the model
    assert t.min_brightness == 40           # overridden on the command line
    assert t.min_contrast == quality.Thresholds().min_contrast   # library default


def test_referable_probability_sums_grades_two_and_up():
    assert referable_probability(np.array([0.4, 0.3, 0.1, 0.1, 0.1])) == pytest.approx(0.3)


def test_crop_ignores_text_outside_the_retina():
    clean = make_retina(size=800)
    labelled = clean.copy()
    cv2.putText(labelled, "2024-01-01 12:00", (5, 790), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (255, 255, 255), 3)
    assert np.array_equal(crop_to_retina(clean), crop_to_retina(labelled))


def test_crop_without_retina_falls_back_to_whole_image():
    assert crop_to_retina(np.zeros((300, 500, 3), np.uint8)).shape == (384, 384, 3)


def model_available():
    from features import FeatureExtractor
    try:
        FeatureExtractor()
        return True
    except Exception:
        return False


@pytest.mark.skipif(not model_available(), reason="ResNet18 weights could not be loaded")
def test_pipeline_end_to_end(tmp_path):
    out = tmp_path / "results.csv"
    run = subprocess.run([sys.executable, os.path.join(ROOT, "pipeline.py"),
                          os.path.join(ROOT, "examples"), "--out", str(out)],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    text = out.read_text()
    assert "p_referable" in text and "re-image" in text
