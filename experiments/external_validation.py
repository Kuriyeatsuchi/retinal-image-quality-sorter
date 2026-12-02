"""
Does the grader work on photos from other hospitals and cameras?

The grader is trained on APTOS-format photos (Aravind Eye Hospital, India).
This script tests it on DeepDRiD (Liu et al., Patterns 2022), regular fundus
photos from diabetes screening programmes in China, graded per eye by the
dataset's ophthalmologists. DeepDRiD comes with a patient-level split: 1,200
training photos (300 patients) and 400 validation photos (100 patients).

Three models are scored on the same 400 DeepDRiD validation photos:
  1. trained on APTOS only (the grader as published),
  2. trained on the DeepDRiD training photos only,
  3. trained on both.
Models 2 and 3 never see a validation patient, so the comparison shows how
much of the gap comes from the change of hospital and camera.

Features are cached (see grading/train_grader.py for the APTOS cache).

Usage:
    python experiments/external_validation.py \
        --aptos-cache features_cache --aptos-labels train.csv valid.csv test.csv \
        --deepdrid-dir DeepDRiD/regular_fundus_images
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "grading"))
from features import FeatureExtractor  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict  # noqa: E402
from train_grader import C_GRID, evaluate, make_model  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
SPLITS = ("regular-fundus-training", "regular-fundus-validation")


def choose_c(X, y, groups):
    """
    Regularisation chosen by 5-fold cross-validated kappa on the training photos only.
    Folds keep each group together: a DeepDRiD patient's four photos, or a cluster of
    near-duplicate APTOS photos.
    """
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    scores = {}
    for c in C_GRID:
        proba = cross_val_predict(make_model(c), X, y, groups=groups, cv=folds,
                                  method="predict_proba")
        scores[c] = cohen_kappa_score(y, proba.argmax(1), weights="quadratic")
    return max(scores, key=scores.get)


def load_aptos(cache, label_paths, groups_csv=None):
    """APTOS features, grades and groups (near-duplicate clusters if given, else one per photo)."""
    grades = {}
    for path in label_paths:
        t = pd.read_csv(path)
        grades.update(dict(zip(t["id_code"].astype(str), t["diagnosis"])))
    clusters = {}
    if groups_csv:
        g = pd.read_csv(groups_csv)
        clusters = dict(zip(g["id_code"].astype(str), g["group"]))
    X, y, groups = [], [], []
    for name in ("train", "val", "test"):
        path = os.path.join(cache, f"{name}.npz")
        if os.path.exists(path):
            z = np.load(path)
            X.append(z["features"])
            ids = [str(i) for i in z["ids"]]
            y.extend(grades[i] for i in ids)
            groups.extend(f"aptos-{clusters.get(i, i)}" for i in ids)
    return np.vstack(X), np.array(y), np.array(groups)


def eye_grades(csv_path):
    """One grade per photo (the grade of the eye it shows) and the photo's patient."""
    t = pd.read_csv(csv_path)
    grade = t["left_eye_DR_Level"].fillna(t["right_eye_DR_Level"]).astype(int)
    ids = t["image_id"].astype(str)
    return dict(zip(ids, grade)), dict(zip(ids, "deepdrid-" + t["patient_id"].astype(str)))


def load_deepdrid(root, cache_path):
    labels, patients = {}, {}
    for split in SPLITS:
        labels[split], patients[split] = eye_grades(os.path.join(root, split, f"{split}.csv"))
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        features = dict(zip((str(i) for i in z["ids"]), z["features"]))
    else:
        paths = {}
        for split in SPLITS:
            for folder, _, files in os.walk(os.path.join(root, split, "Images")):
                for f in files:
                    if f.lower().endswith(".jpg"):
                        paths[os.path.splitext(f)[0]] = os.path.join(folder, f)
        ids = sorted(paths)
        X = FeatureExtractor().from_files([paths[i] for i in ids])
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez(cache_path, ids=np.array(ids), features=X)
        features = dict(zip(ids, X))
    out = {}
    for split in SPLITS:
        ids = [i for i in labels[split] if i in features]
        out[split] = (np.array([features[i] for i in ids]), np.array([labels[split][i] for i in ids]),
                      np.array([patients[split][i] for i in ids]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aptos-cache", required=True)
    p.add_argument("--aptos-labels", nargs="+", required=True)
    p.add_argument("--deepdrid-dir", required=True, help="The regular_fundus_images folder")
    p.add_argument("--deepdrid-cache", default="features_cache/deepdrid.npz")
    p.add_argument("--aptos-groups", help="CSV (id_code, group) of near-duplicate clusters, "
                                          "from experiments/duplicates_and_shortcuts.py")
    args = p.parse_args()

    X_aptos, y_aptos, g_aptos = load_aptos(args.aptos_cache, args.aptos_labels, args.aptos_groups)
    dd = load_deepdrid(args.deepdrid_dir, args.deepdrid_cache)
    X_train, y_train, g_train = dd["regular-fundus-training"]
    X_val, y_val, _ = dd["regular-fundus-validation"]
    print(f"APTOS: {len(y_aptos)} photos, grades {np.bincount(y_aptos, minlength=5).tolist()}")
    print(f"DeepDRiD training: {len(y_train)} photos, grades {np.bincount(y_train, minlength=5).tolist()}")
    print(f"DeepDRiD validation (scored): {len(y_val)} photos, "
          f"grades {np.bincount(y_val, minlength=5).tolist()}")
    print("Ordinal model, regularisation chosen by cross-validation on each training set\n")

    runs = {
        "APTOS only": (X_aptos, y_aptos, g_aptos),
        "DeepDRiD training only": (X_train, y_train, g_train),
        "APTOS + DeepDRiD training": (np.vstack([X_aptos, X_train]), np.r_[y_aptos, y_train],
                                      np.r_[g_aptos, g_train]),
    }
    for name, (X, y, groups) in runs.items():
        c = choose_c(X, y, groups)
        m = evaluate(y_val, make_model(c).fit(X, y).predict_proba(X_val))
        a, r = m["any_dr_vs_none"], m["referable_dr_grade2plus"]
        print(f"{name} (C={c})")
        print(f"  kappa {m['quadratic_weighted_kappa']:.3f}, accuracy {m['accuracy']:.3f}")
        print(f"  any DR:     AUC {a['auc']:.3f}, sensitivity {a['sensitivity']:.3f}, "
              f"specificity {a['specificity']:.3f}")
        print(f"  referable:  AUC {r['auc']:.3f}, sensitivity {r['sensitivity']:.3f}, "
              f"specificity {r['specificity']:.3f}")
        print(f"  recall per grade: {m['recall_per_grade']}\n")


if __name__ == "__main__":
    main()
