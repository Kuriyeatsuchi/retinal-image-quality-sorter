"""
Two-step screening pipeline:

  1. Quality check: is the photo gradeable?          (quality.py)
  2. Disease grading: how severe is the retinopathy?  (grading/)

Only photos that pass step 1 are graded; the rest are flagged for re-imaging.

NOT A MEDICAL DEVICE. This is a research and education project. It has not
been clinically validated and must not be used to diagnose patients or make
referral decisions.

Usage:
    python pipeline.py IMAGE_DIR [--grader trained/grader_deepdrid.json] [--out results.csv]

--grader takes either the shared JSON model in trained/ or a .joblib model
saved by grading/train_grader.py.

A photo is referred when the model's probability of grade 2 or higher (the
same quantity the referable-DR metrics use) reaches the referral threshold.
The shared model stores a threshold and quality thresholds tuned on its own
training data; --refer-threshold and the --min-* options override them.
The "model score" is the model's probability for the predicted grade. It is
not calibrated (training uses balanced class weights), so read it as a
ranking, not as a chance.
"""

import argparse
import csv
import os
import sys

import cv2
import joblib

import quality
from sort_images import list_images

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "grading"))
from features import FeatureExtractor  # noqa: E402
from ordinal import JsonOrdinalModel  # noqa: E402

DEFAULT_GRADER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trained",
                              "grader_deepdrid.json")
GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

DISCLAIMER = ("RESEARCH / EDUCATION ONLY - not a medical device and not clinically validated. "
              "Do not use these results to diagnose patients or make referral decisions.")


def load_grader(path):
    """
    Return (model, grade names, settings) from a JSON model or a train_grader.py .joblib
    file. settings may hold "referral_threshold" and "quality_thresholds".
    """
    if path.endswith(".json"):
        model = JsonOrdinalModel(path)
        return model, GRADE_NAMES, model.metadata
    bundle = joblib.load(path)   # only load .joblib files you created yourself
    return bundle["model"], bundle["grade_names"], {}


def referable_probability(proba):
    """Probability of grade 2 or higher."""
    return float(proba[2:].sum())


def thresholds_from(settings, overrides):
    """Quality thresholds: library defaults, then the model's tuned values, then overrides."""
    values = vars(quality.Thresholds()).copy()
    values.update(settings.get("quality_thresholds", {}))
    values.update({k: v for k, v in overrides.items() if v is not None})
    return quality.Thresholds(**values)


def main():
    p = argparse.ArgumentParser(description="Quality check, then grade diabetic retinopathy.")
    p.add_argument("image_dir")
    p.add_argument("--grader", default=DEFAULT_GRADER,
                   help="JSON model (default: the shared DeepDRiD model) or a .joblib model "
                        "saved by grading/train_grader.py")
    p.add_argument("--out", help="Write results to this CSV")
    p.add_argument("--refer-threshold", type=float,
                   help="Refer when P(grade >= 2) reaches this (default: the model's tuned value, or 0.5)")
    p.add_argument("--min-brightness", type=float)
    p.add_argument("--max-brightness", type=float)
    p.add_argument("--min-contrast", type=float)
    p.add_argument("--min-diameter", type=int, dest="min_diameter_px")
    p.add_argument("--min-sharpness", type=float)
    args = p.parse_args()

    print(DISCLAIMER + "\n")
    model, grade_names, settings = load_grader(args.grader)
    extractor = FeatureExtractor()
    thresholds = thresholds_from(settings, {k: getattr(args, k) for k in vars(quality.Thresholds())})
    refer_at = args.refer_threshold if args.refer_threshold is not None else \
        settings.get("referral_threshold", 0.5)
    print(f"Quality thresholds: {vars(thresholds)}")
    print(f"Refer when P(grade >= 2) >= {refer_at:.2f}\n")

    rows = []
    for path in list_images(args.image_dir):
        name = os.path.basename(path)
        image = cv2.imread(path)
        if image is None:
            rows.append({"file": name, "quality": "unreadable"})
            continue
        ok, reason = quality.decide(quality.measure(image), thresholds)
        row = {"file": name, "quality": "gradeable" if ok else f"ungradeable ({reason})"}
        if ok:
            proba = model.predict_proba(extractor(image)[None])[0]
            grade = int(proba.argmax())
            p_refer = referable_probability(proba)
            row.update({"grade": grade, "grade_name": grade_names[grade],
                        "model_score": round(float(proba[grade]), 3),
                        "p_referable": round(p_refer, 3),
                        "refer": "yes" if p_refer >= refer_at else "no"})
        else:
            row.update({"refer": "re-image"})
        rows.append(row)

        summary = (f"grade {row['grade']} ({row['grade_name']}), P(referable) {row['p_referable']:.2f}"
                   f" -> {'refer' if row['refer'] == 'yes' else 'no referral'}"
                   if ok else "-> re-image")
        print(f"{name:<45} {row['quality']:<32} {summary}")

    if args.out:
        fields = ["file", "quality", "grade", "grade_name", "model_score", "p_referable", "refer"]
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nResults written to {args.out}")
    print("\n" + DISCLAIMER)


if __name__ == "__main__":
    main()
