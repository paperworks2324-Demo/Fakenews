# MDD-MI-LAPINN: Medical Image Deepfake Detection

**Ph.D. Research Demonstration**: a Lightweight Attention-based Physics-Informed Neural Network that classifies a medical image as **Real** or **Fake (tampered)** and shows the attention map behind each decision.

### 🔗 Live demo: https://paperworks2324-demo.github.io/Fakenews/

The trained model runs **entirely in the browser** (ONNX Runtime Web). There is no server, no install and no waiting for a backend, and uploaded images never leave the device.

---

## Demo walkthrough (for the viva)

1. Open the link and wait for the green **"Model ready"** bar (about 31 MB loads once).
2. **Live Detection**: click any sample X-ray. The pipeline steps light up (Input → Pre-processing → Backbone → CBAM → Physics Layer → Decision), and the page shows the verdict, the confidence gauge, the CBAM attention map, the inference time and the ground truth.
3. Upload any image with **drag-and-drop** to test it live.
4. **Batch Analysis**: click *Run on all built-in test samples*, or upload a folder of images, then **Download CSV**.
5. **Experimental Results**: metrics, confusion matrix, ROC curve, training curves and the dataset split.
6. **Architecture** and **About the Research**: the model design and the experimental setup.

## Results

**Held-out test set** (153 images, 58 patients never seen in training): accuracy 100 %, precision 100 %, recall 100 %, specificity 100 %, AUC 1.000.

**5-fold cross-validation grouped by patient** (every patient tested once): **mean accuracy 96.3 % ± 5.6, mean AUC 0.995**.

| Manipulation type (dataset audit) | Images | Detected in CV |
|---|---|---|
| Colour / noise artefacts | 142 | 142 |
| Local edit (< 5 % of pixels) | 122 | 122 |
| Global intensity / texture change | 118 | 115 |
| Rotation 90° / 180° / 270° | 109 | 108 |
| Fake without a real counterpart | 17 | 13 |
| Genuine images | 604 | 571 |
| Left-right mirror only (removed, see below) | 113 | n/a |

## Robustness to preprocessing damage (Dec 2026 update)

Genuine images taken from the project's `processed/`, `train/`, `val/` or `test/` folders were often classified as fake, because faulty preprocessing (8-bit overflow, colour shifts, augmentation) had damaged them. The deployed model now holds **one shared backbone and two heads**:

* **Clean head**: trained on original images (`raw/`).
* **Robust head**: trained on clean and damaged copies of every image, with true labels (`research_code/train_robust.py`).

The page measures image quality (noise and colour) and routes clean images to the clean head and damaged images to the robust head (`research_code/export_dual.py`).

Held-out test patients (never seen in training, in any folder):

| Folder | Condition | Real recognised | Fake detected |
|---|---|---|---|
| raw/ | clean original | 82 / 82 | 68 / 68 |
| processed/ | damaged | 81 / 82 | 44 / 68 |
| train/ (old) | damaged + augmented | 75 / 76 | 44 / 62 |
| val/ (old) | damaged + augmented | 15 / 15 | 8 / 11 |
| test/ (old) | damaged + augmented | 22 / 22 | 20 / 23 |

Damage can destroy forgery traces, so fake detection on damaged copies is lower; genuine images are recognised in 275 of 277 cases.

## Zero-shot evaluation (unseen manipulation types)

Each manipulation type is hidden completely from training; the model is then tested on that unseen type (87 unseen patients, `research_code/zeroshot.py`).

| Held-out (unseen) type | Unseen fakes detected | Real images wrongly flagged |
|---|---|---|
| Local edit (< 5 % of pixels) | 38 / 38 | 0 / 177 |
| Global intensity / texture change | 17 / 27 | 0 / 177 |
| Colour / noise artefacts | 28 / 48 | 0 / 177 |
| Rotation 90° / 180° / 270° | 1 / 33 | 0 / 177 |
| None held out (supervised) | 146 / 146 | 0 / 177 |

## Data issues found and fixed (Dec 2026)

1. **Corrupted `processed/`, `train/` and `test/` folders.** The original preprocessing overflowed 8-bit pixel values, producing coloured contour noise (for example `processed/real/9013941_1.png`). These images look like the noisy fakes, so the model calls them **Fake** even when they sit in a `real` folder. *Fix:* train and test only from `dataset/raw`; `research_code/make_clean_dataset.py` rebuilds clean folders. The web demo now shows an **image-quality warning** for such files.
2. **113 "fake" images were only a left-right mirror of the real X-ray** (`research_code/audit_fakes.py`). A mirrored knee is anatomically valid (it looks like the opposite knee), so it cannot be detected from the image and is not a deepfake. These caused 14 of the 15 errors of the first model. *Fix:* removed as label noise (`research_code/train_clean.py`).

## Architecture

```
Input 224×224×3 → EfficientNetV2-B0 (7×7×1280) → CBAM (channel + spatial attention)
      → Physics-Informed Layer (μ/σ feature constraint) → Feature Fusion + GAP
      → Dense 512 → Dense 256 → Sigmoid  P(fake)
```

About 7.8 M parameters (31 MB ONNX).

## Dataset & protocol

* Knee radiographs, genuine vs. tampered: 1,112 images from 391 patients (`dataset/raw`, after removing 113 mirror-only pairs).
* **Patient-level 70/15/15 split** (seed 42). Real and tampered images of the same patient always stay in the same split, which avoids leakage.
* The EfficientNetV2-B0 backbone is frozen. The CBAM, Physics and dense head is trained with Adam (3e-4), binary cross-entropy, horizontal-flip augmentation and early stopping on validation AUC.

## Repository layout

```
index.html            Demo web app (GitHub Pages)
model/                Trained model (ONNX)
samples/              Held-out test images used in the demo
data/results.json     Metrics, ROC, confusion matrix, training history
research_code/        Training (train.py), ONNX export (export.py), evaluation (results.py), model modules
```

## Reproduce

```bash
cd research_code
pip install -r requirements.txt
python audit_fakes.py <project_folder>          # categorise every fake
python make_clean_dataset.py <project_folder>   # rebuild clean train/val/test from raw
python train_clean.py <project_folder> out_clean
python cv.py <project_folder>                   # 5-fold patient-grouped CV
python export.py      # float32 rebuild + SavedModel export
python -m tf2onnx.convert --saved-model out/savedmodel --opset 17 --output out/mdd_mi_lapinn.onnx
python results.py     # metrics + demo samples
```

*For research use only, not for clinical diagnosis.*
