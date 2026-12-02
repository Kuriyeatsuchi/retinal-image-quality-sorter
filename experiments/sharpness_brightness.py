"""
Should the sharpness score be divided by brightness?

Scaling one photo's brightness by k scales the Laplacian variance by k
squared, so a dimmed copy of a sharp photo scores lower. This script tests on
real photos whether correcting for that helps. It compares the current score
with three normalised versions:

  raw          variance of the Laplacian (the current score)
  mean_norm    divided by the squared mean brightness (exactly cancels k^2)
  sqrtmean     divided by the mean brightness (half the correction)
  std_norm     divided by the variance of the blurred image (contrast-normalised)

and reports, for each:
  - how well it separates DeepDRiD photos by clarity and by overall quality
    (expert labels; AUC),
  - the gap between doctor-graded APTOS photos (which should pass) and the
    blurry example photo (which should fail): APTOS 0.5th percentile / blurry,
  - its correlation with brightness across all photos.

Usage:
    python experiments/sharpness_brightness.py --aptos-dir train_images \
        --deepdrid-dir DeepDRiD/regular_fundus_images --cache sharpness_variants.csv
"""

import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import quality as q  # noqa: E402

VARIANTS = ("raw", "mean_norm", "sqrtmean_norm", "std_norm")
SIGMA = q.SHARPNESS_BLUR_SIGMA
DEEPDRID_SPLITS = ("regular-fundus-training", "regular-fundus-validation")


def variants(image_bgr):
    retina = q.find_retina(image_bgr)
    if retina is None:
        return None
    canvas, inside = q.retina_square(image_bgr[:, :, 1], *retina)
    n = q.SHARPNESS_SIZE
    g = cv2.resize(canvas, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    inside = cv2.resize(inside, (n, n), interpolation=cv2.INTER_NEAREST)
    inside = cv2.erode(inside, np.ones((9, 9), np.uint8)) > 0
    region = q.circle_mask((n, n), n / 2, n / 2, n / 2 * q.SHARPNESS_INNER_FRACTION) & inside
    g = cv2.GaussianBlur(g, (0, 0), SIGMA)
    v = float(cv2.Laplacian(g, cv2.CV_32F)[region].var())
    mean = max(float(g[region].mean()), 1.0)
    sd = max(float(g[region].std()), 1e-3)
    return {"green_mean": mean,
            f"raw_s{SIGMA}": v * 1000,
            f"mean_norm_s{SIGMA}": v * (100 / mean) ** 2 * 1000,
            f"sqrtmean_norm_s{SIGMA}": v * (100 / mean) * 1000,
            f"std_norm_s{SIGMA}": v / sd ** 2 * 1000}


def measure_folder(dataset, folder, recursive=False):
    rows = []
    walk = os.walk(folder) if recursive else [(folder, None, os.listdir(folder))]
    for d, _, files in walk:
        for f in sorted(files):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                image = cv2.imread(os.path.join(d, f))
                v = variants(image) if image is not None else None
                if v:
                    rows.append({"dataset": dataset, "key": os.path.splitext(f)[0], **v})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aptos-dir", help="Doctor-graded photos (all should pass)")
    p.add_argument("--deepdrid-dir", required=True, help="The regular_fundus_images folder")
    p.add_argument("--blurry", default=os.path.join(ROOT, "examples", "ungradeable_blurry.jpg"))
    p.add_argument("--cache", default="sharpness_variants.csv")
    args = p.parse_args()

    if os.path.exists(args.cache):
        table = pd.read_csv(args.cache, dtype={"key": str})
    else:
        rows = measure_folder("aptos", args.aptos_dir)
        for split in DEEPDRID_SPLITS:
            rows += measure_folder("deepdrid", os.path.join(args.deepdrid_dir, split, "Images"),
                                   recursive=True)
        table = pd.DataFrame(rows)
        table.to_csv(args.cache, index=False)

    labels = pd.concat([pd.read_csv(os.path.join(args.deepdrid_dir, s, f"{s}.csv"))
                        for s in DEEPDRID_SPLITS])
    dd = table[table["dataset"] == "deepdrid"].merge(labels, left_on="key", right_on="image_id")
    aptos = table[table["dataset"] == "aptos"]
    blurry = variants(cv2.imread(args.blurry))
    both = pd.concat([aptos, dd])

    print(f"{len(aptos)} doctor-graded APTOS photos, {len(dd)} labelled DeepDRiD photos, "
          f"blurry example: {os.path.basename(args.blurry)}\n")
    print(f"{'variant':<15} {'clarity AUC':>11} {'overall AUC':>11} {'APTOS 0.5%':>11} "
          f"{'blurry':>8} {'gap':>6} {'corr. with brightness':>22}")
    for name in VARIANTS:
        col = f"{name}_s{SIGMA}"
        low = np.quantile(aptos[col], 0.005)
        corr = np.corrcoef(np.log(both[col]), np.log(both["green_mean"]))[0, 1]
        print(f"{name:<15} {roc_auc_score(dd['Clarity'] >= 6, dd[col]):>11.3f} "
              f"{roc_auc_score(dd['Overall quality'] == 1, dd[col]):>11.3f} "
              f"{low:>11.2f} {blurry[col]:>8.2f} {low / blurry[col]:>5.1f}x {corr:>22.2f}")
    print(f"\nBrightness alone (green mean): clarity AUC "
          f"{roc_auc_score(dd['Clarity'] >= 6, dd['green_mean']):.3f}, overall AUC "
          f"{roc_auc_score(dd['Overall quality'] == 1, dd['green_mean']):.3f}")


if __name__ == "__main__":
    main()
