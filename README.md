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

## Results (held-out test set, patient-level split)

| Metric | Value |
|---|---|
| Accuracy | 91.0 % |
| Precision | 100.0 % |
| Recall / Sensitivity | 82.4 % |
| Specificity | 100.0 % |
| F1-score | 90.3 % |
| ROC-AUC | 0.919 |
| MCC | 0.834 |

Test set: 167 images from 58 patients the model never saw in training. Confusion matrix: TN 82, FP 0, FN 15, TP 70.

## Architecture

```
Input 224×224×3 → EfficientNetV2-B0 (7×7×1280) → CBAM (channel + spatial attention)
      → Physics-Informed Layer (μ/σ feature constraint) → Feature Fusion + GAP
      → Dense 512 → Dense 256 → Sigmoid  P(fake)
```

About 7.8 M parameters (31 MB ONNX).

## Dataset & protocol

* Knee radiographs, genuine vs. tampered: 1,225 images from 391 patients (`dataset/raw`).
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
python train.py  <project_folder_with_dataset_and_outputs>  out
python export.py      # float32 rebuild + SavedModel export
python -m tf2onnx.convert --saved-model out/savedmodel --opset 17 --output out/mdd_mi_lapinn.onnx
python results.py     # metrics + demo samples
```

*For research use only, not for clinical diagnosis.*
