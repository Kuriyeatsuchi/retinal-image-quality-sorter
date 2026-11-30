"""
Why does the grader never predict Severe, and does an ordinal model help?

Two parts:

1. Data audit. For each split, compare the grades listed in the labels CSV
   with the grades of the photos actually present in the image folder. If the
   photos on disk are an unrepresentative subset, the model is trained on a
   different mix of grades than the labels suggest.

2. Model comparison on the cached features: the earlier multinomial logistic
   regression against the ordinal classifier (grading/ordinal.py), on the
   fixed test split and with repeated cross-validation on train+validation.
   For each it reports Severe recall, where the Severe test photos end up,
   and referable-DR (grade 2+) sensitivity and specificity, which is what a
   screening programme acts on.

Usage:
    python experiments/severe_grade.py --cache features_cache \
        --train-csv train.csv --train-dir train_images \
        --val-csv valid.csv --val-dir val_images \
        --test-csv test.csv --test-dir test_images
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "grading"))
from train_grader import C_GRID, GRADE_NAMES, MODEL_KINDS, make_model  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
SEVERE = 3


def audit(name, csv_path, image_dir, id_col, label_col):
    table = pd.read_csv(csv_path)
    on_disk = {os.path.splitext(f)[0] for f in os.listdir(image_dir)}
    listed = table[label_col].astype(int)
    present = listed[table[id_col].astype(str).map(lambda i: os.path.splitext(i)[0]).isin(on_disk)]
    counts = lambda s: np.bincount(s, minlength=5).tolist()  # noqa: E731
    print(f"  {name:<6} listed {len(listed):>5} {counts(listed)}   on disk {len(present):>5} {counts(present)}")


def choose_c(X, y, kind):
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = {}
    for c in C_GRID:
        proba = cross_val_predict(make_model(c, kind), X, y, cv=folds, method="predict_proba")
        scores[c] = cohen_kappa_score(y, proba.argmax(1), weights="quadratic")
    return max(scores, key=scores.get)


def summary(y, pred):
    referable, called = y >= 2, pred >= 2
    return {
        "kappa": cohen_kappa_score(y, pred, weights="quadratic"),
        "accuracy": np.mean(pred == y),
        "severe_recall": np.mean(pred[y == SEVERE] == SEVERE),
        "severe_predicted": int(np.sum(pred == SEVERE)),
        "referable_sensitivity": np.mean(called[referable]),
        "referable_specificity": np.mean(~called[~referable]),
    }


def load(cache, name):
    z = np.load(os.path.join(cache, f"{name}.npz"))
    return [str(i) for i in z["ids"]], z["features"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    for split in ("train", "val", "test"):
        p.add_argument(f"--{split}-csv", required=True)
        p.add_argument(f"--{split}-dir", required=True)
    p.add_argument("--id-col", default="id_code")
    p.add_argument("--label-col", default="diagnosis")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    print("1. Grades listed in each labels CSV vs photos present on disk "
          "(counts for grades 0-4)")
    for split in ("train", "val", "test"):
        audit(split, getattr(args, f"{split}_csv"), getattr(args, f"{split}_dir"),
              args.id_col, args.label_col)

    grades = {}
    for split in ("train", "val", "test"):
        t = pd.read_csv(getattr(args, f"{split}_csv"))
        grades.update(dict(zip(t[args.id_col].astype(str).map(lambda i: os.path.splitext(i)[0]),
                               t[args.label_col].astype(int))))
    data = {}
    for split in ("train", "val", "test"):
        ids, X = load(args.cache, split)
        data[split] = (X, np.array([grades[i] for i in ids]))
    X = np.vstack([data["train"][0], data["val"][0]])
    y = np.concatenate([data["train"][1], data["val"][1]])
    X_test, y_test = data["test"]

    print(f"\n2. Models compared ({len(y)} train+validation photos, {len(y_test)} test photos, "
          f"{int(np.sum(y == SEVERE))} Severe in training, {int(np.sum(y_test == SEVERE))} in test)")
    for kind in MODEL_KINDS:
        c = choose_c(X, y, kind)
        pred = make_model(c, kind).fit(X, y).predict(X_test)
        s = summary(y_test, pred)
        cv = []
        folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=0)
        for train, test in folds.split(X, y):
            pred_cv = make_model(c, kind).fit(X[train], y[train]).predict(X[test])
            cv.append(summary(y[test], pred_cv))
        cv_kappa = np.mean([r["kappa"] for r in cv])
        where = np.bincount(pred[y_test == SEVERE], minlength=5)
        print(f"\n  {kind} (C={c})")
        print(f"    test: kappa {s['kappa']:.3f}, accuracy {s['accuracy']:.3f}, "
              f"referable DR sensitivity {s['referable_sensitivity']:.3f}, "
              f"specificity {s['referable_specificity']:.3f}")
        print(f"    test: Severe recall {s['severe_recall']:.3f} "
              f"({s['severe_predicted']} photos called Severe)")
        print("    test: Severe photos were graded as "
              + ", ".join(f"{GRADE_NAMES[g]} {n}" for g, n in enumerate(where) if n))
        print(f"    {args.repeats}x5-fold cross-validation on train+validation: kappa {cv_kappa:.3f}")


if __name__ == "__main__":
    main()
