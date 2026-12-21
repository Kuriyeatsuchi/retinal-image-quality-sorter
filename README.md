# Retinal Image Quality Sorter & DR Grader

[![tests](https://github.com/Kuriyeatsuchi/retinal-image-quality-sorter/actions/workflows/tests.yml/badge.svg)](https://github.com/Kuriyeatsuchi/retinal-image-quality-sorter/actions/workflows/tests.yml)
 
A two-step screening pipeline for retinal (fundus) photos:

1. **Quality check:** sort photos into **Gradeable** and **Ungradeable** so doctors only review photos they can diagnose from, and patients with a bad photo can be re-imaged on the spot.
2. **Disease grading:** estimate diabetic retinopathy (DR) severity, from 0 (none) to 4 (proliferative), for the gradeable photos.

The project started during a data-science training program at **SDAIA** (Saudi Data & AI Authority) in 2024, working with retinal screening images from Saudi clinics.

**[Try the live demo](https://retinal-image-quality-sorter.streamlit.app/)**: upload a fundus photo, adjust the quality thresholds, and see the quality check and DR grade.

> **Disclaimer:** This is a research and education project. It is **not a medical device**, has **not been clinically validated**, and must not be used to diagnose patients or make referral decisions. Any "refer" output is illustrative only.

![Example results](docs/examples.png)

## Contents

| File | What it does |
|---|---|
| `sort_images.py` | Sorts a folder of photos into `Gradeable/` and `Ungradeable/`, with a reason for each rejection |
| `quality.py` | The quality measurements and decision rule |
| `evaluate_sorter.py` | Measures the sorter against human gradability labels and tunes its thresholds |
| `grading/train_grader.py` | Trains and evaluates the DR severity grader |
| `grading/ordinal.py` | The ordinal classifier the grader uses |
| `pipeline.py` | Runs both steps on a folder: quality check, then grade |
| `demo/app.py` | Interactive demo: upload a photo, adjust the thresholds, see the quality check and grade |
| `trained/grader_deepdrid.json` | A ready-to-use grader trained on DeepDRiD (plain JSON, no pickle) |
| `tests/` | Automated tests, run on every push |
| `experiments/` | Scripts behind the results reported below |
| `results/` | Saved outputs of those scripts |

## Quick start 

```bash
pip install -r requirements.txt
python sort_images.py examples --dry-run
```

```
gradeable    gradeable.jpg  (passed all checks)  brightness=112.8, contrast=0.302, diameter=3464px, sharpness=160.94
ungradeable  ungradeable_blurry.jpg  (blurry)  brightness=60.7, contrast=0.107, diameter=1910px, sharpness=1.17
ungradeable  ungradeable_too_dark.jpg  (too dark)  brightness=24.5, contrast=0.61, diameter=3382px, sharpness=29.02
```

Without `--dry-run`, copies of the photos are placed in `sorted/Gradeable/` and `sorted/Ungradeable/`.

To check and grade the photos in one go, or to try it interactively:

```bash
python pipeline.py examples                 # quality check, then grade with the shared model
pip install -r demo/requirements.txt
streamlit run demo/app.py                    # upload a photo in the browser
```

To run the tests: `pip install -r requirements-dev.txt`, then `python -m pytest`.

---

## Step 1: Quality check

### How it works

The retina is located first, by finding the bright circle on the black background. Every measurement is then taken **inside the retina only**, so the black border doesn't skew the results.

| Check | Measurement | Default | Catches |
|---|---|---|---|
| Brightness | Mean HSV value inside the retina | 50 – 240 | Underexposed or saturated photos |
| Contrast | Standard deviation ÷ mean of the green channel inside the retina | ≥ 0.03 | Washed-out photos that are almost uniformly pale. A vivid but crisp photo can be just as bright, but it keeps its contrast. |
| Resolution | Retina diameter in pixels | ≥ 400 px | Thumbnails with too few pixels to grade |
| Sharpness | Variance of the Laplacian of the green channel (×1000), after placing the retina on a square canvas, resizing it to 512 px and blurring it | ≥ 3.5 | Out-of-focus and hazy photos |

Notes on the sharpness check:
- **Square canvas:** cameras often cut off the top and bottom of the retina. The visible part is padded rather than stretched, so the geometry is the same for every photo.
- **Resizing to a fixed size** makes scores comparable between cameras.
- **The blur is deliberately strong.** It removes sensor grain and JPEG compression artifacts, so the score reflects structures at the scale of blood vessels, not how the file was saved. With a lighter blur, re-saving a blurry photo at low JPEG quality was enough to make it look sharp (see below).
- **The green channel** is used because vessels have the most contrast there.

A photo is gradeable only if it passes every check. The sorter also detects **exact duplicate files** and can skip them.

```
python sort_images.py INPUT_DIR [--output DIR] [--report results.csv] [--dry-run]
    --min-brightness 50   --max-brightness 240   --min-contrast 0.03
    --min-diameter 400    --min-sharpness 3.5
    --skip-duplicates     --move                 --legacy  (original v2 rule, for comparison)
```

### Results

**SDAIA sample (51 files, 35 unique photos).** Counting each photo once, the sorter marks 16 as gradeable and 19 as ungradeable: 10 too dark, 7 blurry and 2 washed out. (Counting the duplicate files too, as earlier versions of this README did, gives 29 and 22.) These are exactly the same decisions as the original v2 rule, but now each rejection comes with a reason based on the photo itself, not its file size. Blurry photos that aren't too dark score at most 1.4 for sharpness; gradeable photos score at least 51.

**Decisions should depend on the photo, not the file** ([`experiments/robustness_check.py`](experiments/robustness_check.py), [output](results/robustness_check.txt)). I re-saved each of the 35 unique photos twice: as a low-quality JPEG (quality 60, shrunk to at most 2,000 px wide, never enlarged) and as a quality-100 JPEG:

| Rule | Low-quality JPEG | Quality-100 JPEG |
|---|---|---|
| v2 (file size + whole-image brightness) | 0 / 35 changed | **10 / 35 changed**: blurry photos became "gradeable" just because the file got bigger |
| v3 with a light sharpness blur (earlier version) | **7 / 35 changed**: compression artifacts made blurry photos look sharp | 0 / 35 |
| v3 (current) | **0 / 35** | **0 / 35** |

**Stress test on 1,450 doctor-graded photos from other cameras.** These photos are the APTOS subset that earlier versions of the grader used (see Step 2). Doctors graded every one of them, so a good quality check should reject almost none.
- **First defaults** (minimum diameter 1,000 px, and a sharpness check on an earlier, lighter-blur scale) rejected **364** of them. 331 were rejected for low resolution, but grading accuracy on those photos was just as good as on the rest ([output](results/quality_vs_grading.txt)). The resolution rule was really detecting the camera, the same problem the file-size rule had.
- **Current defaults** reject **0** of the 1,450 ([output](results/stress_test_current_defaults.txt)), and still produce the same 29/22 split on the SDAIA sample. The lowest sharpness among them is 6.6, compared with the 3.5 threshold and at most 1.9 for the blurry SDAIA photos, even after re-saving them. The lowest contrast is 0.048, compared with the 0.03 threshold and 0.02 for the two washed-out SDAIA photos. That includes the 35 doctor-graded photos brighter than 200, which keep a contrast of at least 0.086.

### Measuring it against labels

```bash
python evaluate_sorter.py IMAGE_DIR labels.csv --tune
```

This reports accuracy, balanced accuracy, how many gradeable photos were kept, and how many ungradeable photos were rejected. With `--tune` it searches for better thresholds using 5-fold cross-validation, so the reported estimate isn't measured on the same photos the thresholds were tuned on. It reads the SDAIA metadata format (`Image`, `gradability`) by default. See the top of [`evaluate_sorter.py`](evaluate_sorter.py) for the other options (subfolders, several label files, patient-grouped folds, reusing saved measurements).

### Tested against expert labels: DeepDRiD

The SDAIA photos with gradability labels aren't available to me, so the sorter was tested on **[DeepDRiD](https://github.com/deepdrdoc/DeepDRiD)** instead: 1,600 regular fundus photos from Chinese screening programmes, each labelled by experts for overall quality ("good enough for the diagnosis of retinal diseases" or not) and for clarity. Folds keep each patient's four photos together ([output](results/deepdrid_quality.txt)):

| Target | Thresholds | Good photos kept | Poor photos rejected | Balanced accuracy |
|---|---|---|---|---|
| Overall quality (758 good, 842 poor) | defaults | 0.997 | **0.021** | 0.509 |
| | tuned (cross-validated) | 0.648 | 0.716 | **0.682** |
| Clarity: lesions identifiable (1,445) vs only main vessels (155) | defaults | 0.994 | **0.071** | 0.532 |
| | tuned (cross-validated) | 0.841 | 0.768 | **0.804** |

**The default thresholds don't transfer to these cameras.** They reject almost nothing, because they were set so that none of the 1,450 APTOS photos would be rejected. DeepDRiD's photos score far above the default sharpness threshold (median 44, against 3.5), so even its unclear photos pass. Sharpness itself carries real signal: it separates clear from unclear photos with an AUC of 0.90. Tuned on DeepDRiD, the thresholds become a minimum sharpness of 25 and a minimum brightness of 60, and the sorter rejects about three quarters of the unclear photos. The shared grader (see "Full pipeline") uses these DeepDRiD-tuned thresholds, so its quality check matches its training photos.

Matching DeepDRiD's overall-quality label is harder (0.68 balanced accuracy), because that label also covers artifacts and whether the optic disc and macula are in the frame, which the sorter doesn't measure. **The practical takeaway: run `evaluate_sorter.py --tune` on a labelled sample from each new camera before relying on the sorter.**

### Should sharpness be divided by brightness?

The sharpness score is a variance, so dimming a photo by a factor k lowers its score by k². In principle a dim but sharp photo could be rejected as blurry. [`experiments/sharpness_brightness.py`](experiments/sharpness_brightness.py) tests whether correcting for that helps on real photos ([output](results/sharpness_brightness.txt)):

| Sharpness score | Separates clear from unclear DeepDRiD photos (AUC) | Gap between doctor-graded APTOS photos and the blurry example | Correlation with brightness |
|---|---|---|---|
| **Current (no correction)** | **0.897** | **7.2×** | 0.11 |
| Divided by brightness² | 0.741 | 1.3× | −0.64 |
| Divided by brightness | 0.823 | 3.8× | −0.34 |
| Divided by contrast | 0.736 | none (they overlap) | −0.17 |

**No correction works better.** Across 5,262 real photos the current score barely depends on brightness (correlation 0.11): dim photos aren't just darker copies of bright ones, they are also noisier, and dividing by brightness turns that noise into "sharpness" (correlation −0.64). The current score is kept, and very dim photos are caught by the brightness check.

---

## Step 2: Disease grading

### Results at a glance

The most honest number is how the grader does on photos from a hospital it never saw. On those it does poorly unless it is trained on that hospital's photos:

| Test | Kappa | Referable-DR AUC | Referable-DR sensitivity / specificity |
|---|---|---|---|
| **Another hospital** (DeepDRiD), trained on APTOS only | **0.229** | 0.779 | **0.139** / 0.982 |
| Another hospital, trained on 300 of its other patients | 0.650 | 0.922 | 0.756 / 0.877 |
| Same source (APTOS), cross-validated | 0.826 | 0.973 | 0.896 / 0.923 |

The APTOS numbers overstate what the model learned: on APTOS, which camera took a photo already predicts most of the answer (see "The camera shortcut in APTOS" below). Each row is explained in the sections that follow.

### Approach

The grader uses **transfer learning with a frozen backbone**:
1. The retina is located with the same circle detection as the quality check, cropped to its bounding square, and everything outside the circle (timestamps, labels, camera borders) is blacked out. The crop is resized to 320 px.
2. The photo and its mirror image are passed through **ResNet18 pretrained on ImageNet** (ONNX Model Zoo weights, run with OpenCV, so no deep-learning framework is needed).
3. The 512 features from the final pooling layer go to an **ordinal classifier** ([`grading/ordinal.py`](grading/ordinal.py)): four logistic regressions with balanced class weights, each answering "is the grade higher than k?" ([Frank & Hall, 2001](https://doi.org/10.1007/3-540-44795-4_13)). It uses the fact that the grades are ordered. `--model multinomial` trains a plain multinomial logistic regression instead (see the comparison below).
4. Its regularisation strength is chosen by **5-fold cross-validation** on the 3,296 training and validation photos. The 366 test photos are used only once.

```bash
python grading/train_grader.py \
    --train-csv train.csv --train-dir train_images \
    --val-csv valid.csv   --val-dir val_images \
    --test-csv test.csv   --test-dir test_images
```

### The camera shortcut in APTOS

APTOS photos come from several cameras, and some cameras were used almost only for healthy eyes. [`experiments/duplicates_and_shortcuts.py`](experiments/duplicates_and_shortcuts.py) measures how much that matters ([output](results/duplicates_and_shortcuts.txt)):

| Image resolution | Photos | Healthy |
|---|---|---|
| 1050 × 1050 | 974 | 93% |
| 2048 × 1536 | 351 | **100%** |
| 819 × 614 | 287 | 97% |
| 2416 × 1736 | 638 | 5% |
| 3216 × 2136 | 410 | **0%** |

**A model that sees only the image width, height and retina diameter, and none of the retina itself, reaches an any-DR AUC of 0.966 and a referable-DR AUC of 0.911** (kappa 0.60). So on APTOS, most of the gap between healthy and diseased eyes can be guessed from the camera. The image model does better in the same comparison (any-DR AUC 0.992, referable 0.971), and it still finds disease within a single resolution, where the camera gives nothing away, but with lower AUCs: 0.85–0.98 for any DR and 0.83–0.96 for referable DR. That, and the failure on another hospital's photos, is why the APTOS numbers below should be read as an upper bound.

The same script looks for **near-duplicate photos**: pairs whose perceptual hashes differ in at most 2 of 64 bits *and* whose grader features are almost identical (cosine similarity ≥ 0.99). It finds 148 pairs in 131 groups, covering 270 photos. 43 of those pairs have **different grades**, which is label noise, and 51 pairs straddle the fixed train / validation / test split. All cross-validation below keeps each group in one fold.

### Test results on APTOS (366 photos)

The data is the full APTOS 2019 training set (3,662 photos), split into 2,930 training, 366 validation and 366 test photos as in the course task. The ranges in brackets are 95% confidence intervals: Wilson intervals for sensitivity, specificity and accuracy, and bootstrap intervals for AUC and kappa.

| Metric | Result |
|---|---|
| **Any DR vs none** | AUC 0.997 (0.994–0.999), sensitivity 0.976 (0.940–0.991), specificity 0.970 (0.936–0.986) |
| **Referable DR** (grade 2 or higher) | AUC 0.978 (0.964–0.989), sensitivity 0.891 (0.827–0.933), specificity 0.934 (0.895–0.960) |
| 5-grade agreement (quadratic weighted kappa) | 0.816 (0.764–0.865) |
| 5-grade accuracy | 0.757 (0.710–0.798); always guessing "no DR" would score 0.544 |

![Confusion matrix](results/grader/confusion_matrix.png)

Telling the disease grades apart is the hard part: Moderate is often called Severe or Proliferative, and only 4 of the 17 Severe photos are graded Severe, although all 17 are referred. Full metrics are in [`results/grader/metrics.json`](results/grader/metrics.json).

### Ordinal or multinomial?

[`experiments/repeated_cv.py`](experiments/repeated_cv.py) pools all 3,662 photos and runs 3 repeats of 5-fold cross-validation, with the regularisation chosen inside each training fold and near-duplicate groups kept together ([ordinal](results/grader/repeated_cv.txt), [multinomial](results/grader/repeated_cv_multinomial.txt)):

| Metric | Fixed test split | Cross-validated, ordinal | Cross-validated, multinomial |
|---|---|---|---|
| Kappa | 0.816 | 0.826 | **0.834** |
| Any-DR AUC | 0.997 | 0.994 | 0.993 |
| Any-DR sensitivity / specificity | 0.976 / 0.970 | 0.957 / 0.975 | 0.967 / 0.961 |
| Referable-DR AUC | 0.978 | 0.973 | 0.974 |
| Referable-DR sensitivity / specificity | 0.891 / 0.934 | **0.896** / 0.923 | 0.848 / **0.950** |
| Severe recall | 0.235 | 0.207 | **0.449** |

The fixed split agrees with cross-validation. The two classifiers rank photos equally well (same AUCs) and differ in where they draw the lines: **the ordinal model refers more diseased eyes, at the cost of more false referrals; the multinomial model names Severe more often.** For screening, missing a referable eye is the worse error, so the ordinal model is the default.

**History: why earlier versions never predicted Severe.** Earlier versions trained on a 1,450-photo subset of these labels that came with a course task. [`experiments/severe_grade.py`](experiments/severe_grade.py) showed that the subset was far from random: only 7 of the 154 Severe training photos were in it, and 85% of its photos were grade 0 ([output](results/severe_grade.txt)). With all 3,662 photos, Severe recall rises from 0 to 0.21 (ordinal) or 0.45 (multinomial).

### Does it work on another hospital's photos?

[`experiments/external_validation.py`](experiments/external_validation.py) tests the grader on the 400 DeepDRiD validation photos (100 patients, graded per eye by DeepDRiD's ophthalmologists), which come from different hospitals, cameras and patients than APTOS. Regularisation is chosen by cross-validation that keeps each DeepDRiD patient, and each APTOS near-duplicate group, in one fold ([output](results/external_validation.txt)):

| Trained on | Kappa | Referable-DR AUC | Referable-DR sensitivity / specificity | Severe recall |
|---|---|---|---|---|
| APTOS only | **0.229** | 0.779 | **0.139** / 0.982 | 0.044 |
| DeepDRiD training photos only (300 other patients) | 0.650 | **0.922** | 0.756 / 0.877 | 0.353 |
| APTOS + DeepDRiD training photos | 0.650 | 0.899 | 0.733 / 0.855 | 0.412 |

**Trained on APTOS alone, the grader does not generalise:** on photos from another hospital it calls most diseased eyes healthy and catches only 14% of referable cases. The method itself works there: trained on DeepDRiD photos from other patients, the same pipeline reaches a kappa of 0.65 and a referable-DR AUC of 0.92. It needs training photos from the cameras it will be used on, and adding APTOS photos to those doesn't help, which fits APTOS teaching partly camera-specific cues.

### Full pipeline

```bash
python pipeline.py IMAGE_DIR --out screening.csv
python pipeline.py IMAGE_DIR --grader results/grader/grader.joblib --out screening.csv
```

Each photo is either flagged for **re-imaging** or given a grade, **P(referable)** (the model's probability of grade 2 or higher) and a refer / don't-refer suggestion. A photo is referred when P(referable) reaches the referral threshold, the same quantity the referable-DR metrics above are computed from. The "model score" column is the probability of the predicted grade; it is not calibrated (training uses balanced class weights), so read it as a ranking, not a chance. These suggestions are illustrative only (see the disclaimer at the top).

By default it uses [`trained/grader_deepdrid.json`](trained/grader_deepdrid.json), an ordinal grader trained on all 1,600 DeepDRiD photos. It is stored as plain numbers rather than a pickle, so it is safe to download and load, and it carries settings tuned on the same photos:
- **Referral threshold 0.26**: the P(referable) at which patient-grouped cross-validation on DeepDRiD refers 90% of referable eyes (specificity 0.72).
- **Quality thresholds** tuned on DeepDRiD's clarity labels (minimum brightness 60, minimum sharpness 25), so the quality check matches the photos the grader expects.

`--refer-threshold` and the `--min-*` options override them. Trained on 1,200 of those photos, the same model scores a kappa of 0.65 and a referable-DR AUC of 0.92 on the other 400. Expect it to do worse on photos from other cameras. The APTOS-trained grader isn't shared, to stay on the safe side of the APTOS competition's data rules; to use it, download the APTOS data and create `grader.joblib` with `train_grader.py`.

---

## Limitations and next steps

- **The sorter's default thresholds are camera-specific.** They were set on the SDAIA sample and the APTOS photos, and on DeepDRiD they reject almost no poor photos until they are re-tuned. Each new camera needs a labelled sample and `evaluate_sorter.py --tune`. The SDAIA metadata includes clinician gradability labels for 1,332 photos; testing on those photos would still be the most relevant check for Saudi clinics.
- **The sorter doesn't check framing or artifacts.** DeepDRiD's quality label also covers whether the optic disc and macula are in view and whether artifacts cover the retina, which is why tuned thresholds only reach 0.68 balanced accuracy on it.
- **The contrast check only catches fully washed-out photos.** It cleanly separates the two pale, featureless SDAIA photos (contrast 0.02) from every doctor-graded photo (0.048 or more). Moderately hazy photos (0.07–0.10), however, overlap with sharp doctor-graded ones, so contrast alone can't reject them. The sharpness check catches those instead.
- **APTOS lets the camera stand in for the disease.** Image resolution alone predicts referable DR with an AUC of 0.91 there, so the APTOS results are an upper bound. Within one camera the image model still finds disease, but less reliably.
- **The grader doesn't transfer across hospitals.** Trained on APTOS alone, it catches only 14% of referable cases on DeepDRiD. It needs training photos from the cameras it will be used on.
- **The grader's backbone is frozen, at 320 px.** At that resolution the smallest lesions (microaneurysms) are hard to see, which fits the low Mild recall. Fine-tuning a network end to end at higher resolution, or using features from a model pretrained on retinal photos, would likely help both this and the transfer problem.
- **Severe is still hard to recognise as its own grade.** Only 5% of the photos are Severe. The ordinal model refers every Severe test eye but grades only about 2 in 10 of them as Severe.
- **The labels are noisy.** 43 of the 148 near-duplicate pairs in APTOS have different grades.
- **The sharpness score depends on exposure in principle.** Dimming a photo lowers its score, but on real photos dividing by brightness made blur detection worse, so the score is left as is (see Step 1). Very dim photos are caught by the brightness check instead.

## Project history

1. **v1:** file size only. Anything under 1 MB was considered ungradeable.
2. **v2:** added a whole-image HSV brightness check, lowered the size threshold to 109 KB, and parallelised the processing.
3. **v3 (current):**
   - Measurements are taken inside the retina only.
   - File size is replaced by resolution and sharpness. Sharpness is measured at blood-vessel scale, so JPEG compression doesn't affect it.
   - Added a contrast check for washed-out photos, duplicate detection, and an evaluation and tuning tool.
   - Thresholds were stress-tested on doctor-graded photos.
   - Added the DR grader and the full pipeline, with confidence intervals and repeated cross-validation.
   - Switched the grader to an ordinal model and traced the missing Severe grade to the training photos on disk.
   - Retrained on all 3,662 APTOS photos instead of a 1,450-photo subset.
   - Tested the sorter and the grader on DeepDRiD, a dataset from different hospitals and cameras.
   - Added automated tests, a shareable trained grader and an interactive demo.
   - Measured the camera shortcut and near-duplicates in APTOS, made the grader use the quality check's retina crop, referred by P(referable) with a tuned threshold, and kept patients and near-duplicates in one fold everywhere.

## Data

**No datasets are included.**
- The SDAIA screening images and metadata contain clinical information that can't be shared.
- The grader is trained on the **APTOS 2019 Blindness Detection** training set ([Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection), 3,662 photos from Aravind Eye Hospital, labelled 0–4), split into training, validation and test sets as in the course task. Earlier versions used a 1,450-photo subset of it.
- External tests use **DeepDRiD** ([github.com/deepdrdoc/DeepDRiD](https://github.com/deepdrdoc/DeepDRiD), CC BY-SA 4.0): R. Liu et al., "DeepDRiD: Diabetic Retinopathy—Grading and Image Quality Estimation Challenge", *Patterns* 3(6), 100512, 2022, [doi:10.1016/j.patter.2022.100512](https://doi.org/10.1016/j.patter.2022.100512). Only summary results are included here.
- The `examples/` folder contains three sample photos, with camera metadata removed, so the sorter can be run out of the box.
- The ResNet18 weights ([ONNX Model Zoo](https://github.com/onnx/models), Apache-2.0) are downloaded automatically on first use and checked against a SHA-256 checksum. If the download link ever stops working, download `resnet18-v1-7.onnx` from the ONNX Model Zoo yourself and place it in `models/`.

## License

The **code** is released under the [MIT License](LICENSE). The shared grader in `trained/` is derived from DeepDRiD and is released under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), crediting Liu et al. (see Data). The retinal photographs in `examples/`, and the preview image built from them, come from clinical screening data and are **not** covered by the license. They're included only to demonstrate the tool and may not be reused or redistributed.
