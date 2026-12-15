# Model Evaluation Results

This document summarizes the recorded evaluation results for the Flower Classification Using Deep Learning project. All metrics below are from the existing project evaluations.

---

## 1. Dataset Split

The cleaned dataset (`Dataset_Clean/`) contains **2,948** flower images across five classes:

| Split | Images |
|---|---:|
| Training | 2,061 |
| Validation | 440 |
| Testing | 447 |
| **Total** | **2,948** |

---

## 2. Final Model Summary (Fine-Tuned EfficientNetB0)

- **Model File:** `models/Flower_Final_EfficientNet.keras`
- **Input Shape:** `224 × 224 × 3` (RGB)
- **Output Classes (in order):** `["frangipani", "hibiscus", "lotus", "marigold", "rose"]`

### Training, Validation, and Test Metrics

| Metric | Result |
|---|---:|
| Training Accuracy | 96.22% |
| Validation Accuracy | 95.00% |
| **Test Accuracy** | **95.97%** (429 / 447 correct) |
| Training Loss | 0.1358 |
| Validation Loss | 0.1990 |
| Test Loss | 0.1598 |

---

## 3. Per-Class Test Recall

| Flower Class | Test Recall |
|---|---:|
| Frangipani | 97.73% |
| Hibiscus | 95.56% |
| Lotus | 96.63% |
| Marigold | 94.44% |
| Rose | 95.56% |

All five classes achieved over 94% recall on the held-out test set.

---

## 4. Demonstration & External Evaluations

| Evaluation Set | Result | Notes |
|---|---:|---|
| New Demonstration Images (25 images) | 92.00% (23 / 25) | 5 images per class in `new_demo_images/` |
| External Test (79 images) | 82.28% | Independent external images |
| Fresh Test (105 images) | 78.10% | Additional unseen test images |
| Garden Rose Recall (28 images) | 100.00% | Targeted rose evaluation |
| Garden Rose Scope (118 images) | 90.68% | Supplementary evaluation after reviewing earlier results |

---

## 5. Available Visual Artifacts

The following evaluation plots are included in the project root:
- `efficientnet_training_curves.png` — Initial EfficientNetB0 training and validation curves
- `efficientnet_finetuning_curves.png` — Fine-tuned EfficientNetB0 training and validation curves
- `efficientnet_finetuned_confusion_matrix.png` — Confusion matrix on the test set
- `clean_training_curves.png` & `clean_finetuning_curves.png` — MobileNetV2 training curves
- `garden_rose_scope_confusion_matrix.png` — Garden Rose Scope confusion matrix
