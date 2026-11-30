import numpy as np
import pandas as pd

import evaluate_sorter
import quality
from train_grader import evaluate, wilson_interval


def test_scores_count_kept_and_rejected_photos():
    s = evaluate_sorter.scores([True, True, False, False], [True, False, False, True])
    assert (s["tp"], s["fn"], s["tn"], s["fp"]) == (1, 1, 1, 1)
    assert s["balanced_accuracy"] == 0.5


def test_predict_applies_every_threshold():
    df = pd.DataFrame({"brightness": [100, 20, 100], "contrast": [0.3, 0.3, 0.3],
                       "diameter_px": [1000, 1000, 1000], "sharpness": [10, 10, 1]})
    assert evaluate_sorter.predict(df, quality.Thresholds()).tolist() == [True, False, False]


def test_labels_match_names_with_or_without_extension(tmp_path):
    (tmp_path / "patient1").mkdir()
    for name in ("a.jpg", "patient1/b.jpg"):
        (tmp_path / name).write_bytes(b"")
    labels_csv = tmp_path / "labels.csv"
    pd.DataFrame({"image_id": ["a", "b", "missing"], "quality": [1, 0, 1],
                  "patient": [7, 8, 9]}).to_csv(labels_csv, index=False)
    available = evaluate_sorter.find_images(str(tmp_path), recursive=True)
    labels, groups = evaluate_sorter.load_labels(str(labels_csv), "image_id", "quality",
                                                 available, group_col="patient")
    assert labels == {"a": True, "b": False}
    assert groups == {"a": 7, "b": 8}


def test_custom_positive_values(tmp_path):
    (tmp_path / "x.jpg").write_bytes(b"")
    labels_csv = tmp_path / "labels.csv"
    pd.DataFrame({"Image": ["x.jpg"], "Clarity": [8]}).to_csv(labels_csv, index=False)
    available = evaluate_sorter.find_images(str(tmp_path), recursive=False)
    labels, _ = evaluate_sorter.load_labels(str(labels_csv), "Image", "Clarity", available,
                                            positive={"6", "8", "10"})
    assert labels == {"x.jpg": True}


def test_wilson_interval_stays_inside_zero_and_one():
    assert wilson_interval(10, 10)[1] == 1.0
    lo, hi = wilson_interval(5, 10)
    assert 0 < lo < 0.5 < hi < 1


def test_grader_metrics_on_perfect_predictions():
    y = np.array([0, 0, 1, 2, 3, 4, 2, 0])
    m = evaluate(y, np.eye(5)[y])
    assert m["quadratic_weighted_kappa"] == 1.0
    assert m["referable_dr_grade2plus"]["sensitivity"] == 1.0
