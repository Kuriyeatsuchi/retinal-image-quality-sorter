"""
Two checks on the APTOS grading data that can inflate its results.

1. Near-duplicate photos. Two photos count as near-duplicates when their
   perceptual hashes differ in at most 2 of 64 bits AND their grader features
   are almost identical (cosine similarity >= 0.99). Near-duplicates are
   grouped into clusters, which are saved so cross-validation can keep each
   cluster in one fold (repeated_cv.py --groups). The script reports how many
   clusters there are, how often their grades disagree, and how many straddle
   the fixed train / validation / test split.

2. The camera shortcut. APTOS photos come from several cameras, and some
   cameras were used almost only for healthy eyes. A "camera-only" model that
   sees nothing but the image width, height and retina diameter is trained
   with the same cross-validation as the grader. If it scores well, part of
   what the image model measures is the camera. The image model is then
   scored within single camera resolutions, where the camera gives nothing
   away.

Usage:
    python experiments/duplicates_and_shortcuts.py --images train_images \
        --labels train.csv valid.csv test.csv --cache features_cache \
        --info aptos_info.csv --groups-out aptos_groups.csv
"""

import argparse
import os
import sys
import warnings

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "grading"))
import quality  # noqa: E402
from train_grader import make_model  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
HASH_BITS = 2          # perceptual-hash bits that may differ
MIN_COSINE = 0.99      # grader-feature similarity required as well
C = 0.3                # ordinal-model regularisation, as chosen by train_grader.py on APTOS
SPLIT_FILES = ("train", "val", "test")


def phash(image_bgr):
    """64-bit DCT perceptual hash, as a string of 0s and 1s."""
    gray = cv2.resize(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), (32, 32),
                      interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(gray))[:8, :8]
    return "".join("1" if b else "0" for b in (dct > np.median(dct)).flatten())


def image_info(image_dir, ids):
    rows = []
    files = {os.path.splitext(f)[0]: f for f in os.listdir(image_dir)}
    for i, key in enumerate(ids, 1):
        image = cv2.imread(os.path.join(image_dir, files[key]))
        m = quality.measure(image)
        rows.append({"key": key, "width": image.shape[1], "height": image.shape[0],
                     "diameter_px": m.diameter_px, "phash": phash(image)})
        if i % 500 == 0:
            print(f"  measured {i}/{len(ids)}", flush=True)
    return pd.DataFrame(rows)


def clusters(hashes, features):
    """Union-find over pairs that pass both near-duplicate tests."""
    bits = np.packbits(np.array([[c == "1" for c in h] for h in hashes]), axis=1)
    unit = features / np.linalg.norm(features, axis=1, keepdims=True)
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    for i in range(len(hashes)):
        distance = np.unpackbits(bits[i] ^ bits[i + 1:], axis=1).sum(axis=1)
        for j in np.flatnonzero(distance <= HASH_BITS) + i + 1:
            if unit[i] @ unit[j] >= MIN_COSINE:
                pairs.append((i, j))
                parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(hashes))]), pairs


def scores(y, proba):
    referable, any_dr = proba[:, 2:].sum(axis=1), proba[:, 1:].sum(axis=1)
    return (cohen_kappa_score(y, proba.argmax(axis=1), weights="quadratic"),
            roc_auc_score(y >= 1, any_dr), roc_auc_score(y >= 2, referable))


def cross_validated(model_fn, X, y, groups, repeats=3):
    results = []
    for seed in range(repeats):
        proba = np.zeros((len(y), 5))
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in folds.split(X, y, groups):
            model = model_fn().fit(X[train], y[train])
            p = np.zeros((len(test), 5))
            p[:, model.classes_] = model.predict_proba(X[test])
            proba[test] = p
        results.append(scores(y, proba))
    return np.mean(results, axis=0), proba


def camera_model():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.1, max_iter=200,
                                          class_weight="balanced", random_state=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", nargs="+", required=True, help="train, validation and test CSVs")
    p.add_argument("--cache", required=True, help="Feature cache from train_grader.py")
    p.add_argument("--images", help="Folder with all the photos (needed unless --info exists)")
    p.add_argument("--info", default="aptos_info.csv", help="Cached image sizes and hashes")
    p.add_argument("--groups-out", default="aptos_groups.csv")
    args = p.parse_args()

    split_of, grade = {}, {}
    for name, path in zip(SPLIT_FILES, args.labels):
        t = pd.read_csv(path)
        for key, g in zip(t["id_code"].astype(str), t["diagnosis"]):
            split_of[key], grade[key] = name, int(g)
    features = {}
    for name in SPLIT_FILES:
        z = np.load(os.path.join(args.cache, f"{name}.npz"))
        features.update(zip((str(i) for i in z["ids"]), z["features"]))
    ids = sorted(k for k in grade if k in features)

    if os.path.exists(args.info):
        info = pd.read_csv(args.info, dtype={"key": str, "phash": str})
    else:
        info = image_info(args.images, ids)
        info.to_csv(args.info, index=False)
    info = info.set_index("key").loc[ids]
    X = np.array([features[k] for k in ids])
    y = np.array([grade[k] for k in ids])

    # 1. Near-duplicates
    cluster, pairs = clusters(info["phash"].tolist(), X)
    sizes = pd.Series(cluster).value_counts()
    multi = sizes[sizes > 1]
    in_multi = np.isin(cluster, multi.index)
    disagree = sum(y[i] != y[j] for i, j in pairs)
    cross = sum(split_of[ids[i]] != split_of[ids[j]] for i, j in pairs)
    print("1. Near-duplicates "
          f"(perceptual hash within {HASH_BITS} bits and feature cosine >= {MIN_COSINE})")
    print(f"   {len(pairs)} pairs in {len(multi)} clusters, covering {in_multi.sum()} of "
          f"{len(ids)} photos")
    print(f"   pairs with different grades: {disagree}")
    print(f"   pairs split across train / validation / test: {cross}")
    pd.DataFrame({"id_code": ids, "group": cluster}).to_csv(args.groups_out, index=False)
    print(f"   clusters saved to {args.groups_out}")

    # 2. Camera shortcut
    camera = np.column_stack([info["width"], info["height"], info["diameter_px"]]).astype(float)
    print("\n2. Can the camera alone predict the grade? "
          "(3 x 5-fold cross-validation, near-duplicates kept together)")
    print("   mean grade by image resolution (resolutions with 40+ photos):")
    res = info["width"].astype(str) + "x" + info["height"].astype(str)
    table = pd.DataFrame({"res": res.values, "y": y}).groupby("res")["y"]
    for r, n in table.count().sort_values(ascending=False).items():
        if n >= 40:
            g = table.get_group(r)
            print(f"     {r:<10} {n:>4} photos   mean grade {g.mean():.2f}   "
                  f"healthy {np.mean(g == 0):.0%}")
    (k_cam, a_cam, r_cam), _ = cross_validated(camera_model, camera, y, cluster)
    (k_img, a_img, r_img), proba = cross_validated(lambda: make_model(C), X, y, cluster)
    print(f"\n   {'model':<40} {'kappa':>6} {'any-DR AUC':>11} {'referable AUC':>14}")
    print(f"   {'camera only (width, height, diameter)':<40} {k_cam:>6.3f} {a_cam:>11.3f} {r_cam:>14.3f}")
    print(f"   {'image model (ordinal grader)':<40} {k_img:>6.3f} {a_img:>11.3f} {r_img:>14.3f}")

    print("\n   Image model within single resolutions (where the camera gives nothing away;")
    print("   resolutions with at least 20 photos on each side of the cut):")
    for cut, name in ((1, "any DR"), (2, "referable DR")):
        target = y >= cut
        score = proba[:, cut:].sum(axis=1)
        rows = []
        for r in res.unique():
            sel = (res == r).values
            if target[sel].sum() >= 20 and (~target[sel]).sum() >= 20:
                rows.append((r, sel.sum(), roc_auc_score(target[sel], score[sel])))
        for r, n, auc in sorted(rows, key=lambda t: -t[1]):
            print(f"     {name:<13} {r:<10} {n:>4} photos   AUC {auc:.3f}")


if __name__ == "__main__":
    main()
