"""
Measure how well the quality sorter agrees with human gradability labels,
and optionally search for better thresholds.

Labels CSV: one row per image, with a file-name column and a label column.
Labels are read as gradeable if they look like "gradable", "gradeable",
"yes", "1" or "true" (or match --positive), and as ungradeable otherwise.
The column names default to "Image" and "gradability" (the format of the
SDAIA Athka metadata) and can be changed with --file-col / --label-col.
File names may be given with or without their extension, and --recursive
finds images in subfolders (as in DeepDRiD, where each patient has a folder).

Usage:
    python evaluate_sorter.py IMAGE_DIR LABELS_CSV [--tune] [--report measurements.csv]

    # DeepDRiD: expert "overall quality" labels, one folder per patient
    python evaluate_sorter.py regular_fundus_images \
        regular-fundus-training.csv regular-fundus-validation.csv --recursive \
        --file-col image_id --label-col "Overall quality" --group-col patient_id --tune

With --tune, thresholds are searched with 5-fold cross-validation so the
reported accuracy is not measured on the same images the thresholds were
chosen on. --group-col keeps all photos of one patient in the same fold.
Measuring is the slow part: --report saves the measurements, and
--measurements reuses them on a later run.
"""

import argparse
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

import quality
from sort_images import assess

POSITIVE = {"gradable", "gradeable", "yes", "y", "1", "true", "good"}

SEARCH_GRID = {
    "min_brightness": [30, 40, 50, 60, 70],
    "max_brightness": [200, 220, 240, 256],
    "min_contrast": [0.0, 0.02, 0.03, 0.04, 0.06],
    "min_diameter_px": [0, 400, 600, 800, 1000],
    # Sharpness scores depend on the camera (sharp DeepDRiD photos score 25-70),
    # so the search goes well above the default of 3.5.
    "min_sharpness": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 7.0, 10.0,
                      15.0, 20.0, 25.0, 30.0, 40.0, 50.0],
}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def find_images(image_dir, recursive):
    """Map each image's file name, and its name without extension, to its path."""
    if recursive:
        found = [os.path.join(d, f) for d, _, fs in os.walk(image_dir) for f in fs]
    else:
        found = [os.path.join(image_dir, f) for f in os.listdir(image_dir)]
    paths = {}
    for path in sorted(found):
        name = os.path.basename(path)
        if name.lower().endswith(IMAGE_EXTENSIONS):
            paths.setdefault(name, path)
            paths.setdefault(os.path.splitext(name)[0], path)
    return paths


def load_labels(path, file_col, label_col, available, positive=POSITIVE, group_col=None):
    """Labels (True = gradeable) and optional patient groups, keyed by file name or id."""
    paths = [path] if isinstance(path, str) else path
    table = pd.concat([pd.read_csv(p) for p in paths]).dropna(subset=[file_col, label_col])
    table = table[table[file_col].astype(str).isin(available)]
    if table.empty:
        raise SystemExit("None of the labelled files were found in the image folder.")
    table = table.drop_duplicates(subset=file_col)
    keys = table[file_col].astype(str)
    labels = table[label_col].astype(str).str.strip().str.lower().isin(positive)
    groups = dict(zip(keys, table[group_col])) if group_col else None
    return dict(zip(keys, labels)), groups


def measure_all(paths):
    rows = []
    for i, path in enumerate(paths, 1):
        r = assess(path, quality.Thresholds())
        rows.append(r)
        if i % 100 == 0 or i == len(paths):
            print(f"  measured {i}/{len(paths)}", flush=True)
    return pd.DataFrame(rows)


def predict(df, t: quality.Thresholds):
    return (
        df["brightness"].ge(t.min_brightness)
        & df["brightness"].le(t.max_brightness)
        & df["contrast"].ge(t.min_contrast)
        & df["diameter_px"].ge(t.min_diameter_px)
        & df["sharpness"].ge(t.min_sharpness)
    ).to_numpy()


def scores(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    tp = np.sum(y_pred & y_true)
    tn = np.sum(~y_pred & ~y_true)
    fp = np.sum(y_pred & ~y_true)
    fn = np.sum(~y_pred & y_true)
    sens = tp / max(1, tp + fn)          # gradeable photos correctly kept
    spec = tn / max(1, tn + fp)          # ungradeable photos correctly rejected
    return {
        "accuracy": (tp + tn) / len(y_true),
        "balanced_accuracy": (sens + spec) / 2,
        "kept_gradeable": sens,
        "rejected_ungradeable": spec,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def best_thresholds(df, y):
    best, best_score = None, -1
    keys = list(SEARCH_GRID)
    for values in itertools.product(*(SEARCH_GRID[k] for k in keys)):
        t = quality.Thresholds(**dict(zip(keys, values)))
        s = scores(y, predict(df, t))["balanced_accuracy"]
        if s > best_score:
            best, best_score = t, s
    return best


def print_scores(title, s):
    print(f"\n{title}")
    print(f"  accuracy                        {s['accuracy']:.3f}")
    print(f"  balanced accuracy               {s['balanced_accuracy']:.3f}")
    print(f"  gradeable photos kept           {s['kept_gradeable']:.3f}")
    print(f"  ungradeable photos rejected     {s['rejected_ungradeable']:.3f}")
    print(f"  confusion: kept-good {s['tp']}, rejected-bad {s['tn']}, "
          f"kept-bad {s['fp']}, rejected-good {s['fn']}")


def main():
    p = argparse.ArgumentParser(description="Evaluate the sorter against gradability labels.")
    p.add_argument("image_dir")
    p.add_argument("labels_csv", nargs="+", help="One or more labels CSVs")
    p.add_argument("--file-col", default="Image")
    p.add_argument("--label-col", default="gradability")
    p.add_argument("--positive", nargs="+",
                   help="Label values that mean gradeable (default: gradable, yes, 1, true, ...)")
    p.add_argument("--recursive", action="store_true", help="Look for images in subfolders too")
    p.add_argument("--group-col", help="Column (e.g. patient id) kept together in one fold")
    p.add_argument("--tune", action="store_true", help="Search thresholds with cross-validation")
    p.add_argument("--report", help="Save per-image measurements, labels and decisions to this CSV")
    p.add_argument("--measurements", help="Reuse measurements saved earlier with --report")
    args = p.parse_args()

    positive = {v.strip().lower() for v in args.positive} if args.positive else POSITIVE
    if args.measurements:
        saved = pd.read_csv(args.measurements)
        saved["file"] = saved["file"].astype(str)
        by_key = {}
        for _, row in saved.iterrows():
            by_key.setdefault(row["file"], row)
            by_key.setdefault(os.path.splitext(row["file"])[0], row)
        available = by_key
    else:
        available = find_images(args.image_dir, args.recursive)

    labels, groups = load_labels(args.labels_csv, args.file_col, args.label_col, available,
                                 positive, args.group_col)
    files = sorted(labels)
    y = np.array([labels[f] for f in files])
    print(f"{len(files)} labelled images: {y.sum()} gradeable, {(~y).sum()} ungradeable")

    if args.measurements:
        df = pd.DataFrame([available[f] for f in files]).reset_index(drop=True)
    else:
        df = measure_all([available[f] for f in files])
    df["true_label"] = np.where(y, "gradeable", "ungradeable")
    readable = df["label"].ne("skipped").to_numpy()
    if not readable.all():
        print(f"  {np.sum(~readable)} images could not be read and are counted as rejected")
    cols = ["brightness", "contrast", "diameter_px", "sharpness"]
    df[cols] = df[cols].fillna(-1)

    default = quality.Thresholds()
    print_scores("Default thresholds", scores(y, predict(df, default)))

    if args.tune:
        oof = np.zeros(len(y), bool)
        if groups:
            folds = StratifiedGroupKFold(5, shuffle=True, random_state=0)
            splits = folds.split(df, y, groups=[groups[f] for f in files])
        else:
            splits = StratifiedKFold(5, shuffle=True, random_state=0).split(df, y)
        for train_idx, test_idx in splits:
            t = best_thresholds(df.iloc[train_idx], y[train_idx])
            oof[test_idx] = predict(df.iloc[test_idx], t)
        print_scores("Tuned thresholds (5-fold cross-validated estimate)", scores(y, oof))
        final = best_thresholds(df, y)
        print("\nThresholds tuned on all labelled images (use these going forward):")
        for k, v in vars(final).items():
            print(f"  --{k.replace('_px', '').replace('_', '-')} {v}")

    if args.report:
        df["predicted_default"] = np.where(predict(df, default), "gradeable", "ungradeable")
        df.to_csv(args.report, index=False)
        print(f"\nPer-image results written to {args.report}")


if __name__ == "__main__":
    main()
