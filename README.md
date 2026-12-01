# Crohn's Disease Lesion Classification in Capsule Endoscopy

Semester project for **Advanced Deep Learning (ICLS, ZHAW — Autumn 2026)**.

## Overview
Video Capsule Endoscopy (VCE) captures tens of thousands of frames per patient, making manual review for Crohn's disease lesions time-consuming. In this project, we systematically compare three deep learning paradigms on the **CrohnIPI** dataset (3,484 RGB frames, 7 classes):

1. **Supervised CNN Baseline:** ImageNet-pretrained **ResNet-50** (ablation over loss weighting & dropout).
2. **General Vision Transformer Adaptation:** Pretrained **ViT / DINOv2** fine-tuned on medical VCE images.
3. **Self-Supervised Contrastive Learning:** **SimCLR** pretrained on unlabeled **Kvasir-Capsule** frames, then fine-tuned on CrohnIPI.

We further evaluate **Grad-CAM** visual explanations and **MC-Dropout** uncertainty estimation for clinical triage (deferring uncertain frames to a physician).

## Repository Structure
```text
crohn-vce-adl/
├── data/splits/crohn_splits.csv   # Shared official 5-fold split (Train: 1-3, Val: 4, Test: 5)
├── notebooks/
│   ├── 01_eda_and_split.ipynb     # Data inspection, class imbalance analysis & split generation
│   └── 02_baseline_resnet50.ipynb # ResNet-50 experiments, Grad-CAM & MC-Dropout
├── src/
│   ├── dataset.py                 # Shared PyTorch Dataset, DataLoaders & class weights
│   └── evaluate.py                # Shared metrics (Acc, Balanced Acc, Macro-F1) & confusion matrices
├── results/                       # Saved JSON metrics and figures
└── requirements.txt
```

## Dataset & Split
- **CrohnIPI** ([Zenodo](https://zenodo.org/records/14616507)): 3,484 labeled frames (`320×320` RGB) across 7 classes (`Normal`, `Erythema`, `Oedema`, `Aphthoid Ulcer`, `Ulcer 3-10 mm`, `Ulcer >10 mm`, `Stenosis`), exhibiting a ~17× class imbalance.
- **Shared Split:** Official Folds 1–3 for Train (`n=2,091`), Fold 4 for Validation (`n=697`), and Fold 5 for Test (`n=696`).
- **Kvasir-Capsule** ([Simula](https://datasets.simula.no/kvasir-capsule)): Unlabeled VCE frames used for SimCLR contrastive pretraining.

## Results Summary (Test Set, n = 696)

| Model | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 |
| :--- | :---: | :---: | :---: | :---: |
| ResNet-50 (Exp A — Unweighted CE) | 0.8592 | 0.7406 | 0.7526 | 0.8561 |
| **ResNet-50 (Exp C — Sqrt Weights + Dropout 0.2)** | **0.8606** | **0.7548** | **0.7640** | **0.8582** |
| ViT / DINOv2 *(in progress)* | — | — | — | — |
| SimCLR + Fine-tuning *(in progress)* | — | — | — | — |

**MC-Dropout Clinical Triage (ResNet-50 Exp C, T=30):** Referring the top 20% most uncertain frames to a physician improves automated performance on the remaining 80% from `0.7600` to **`0.8664` Macro-F1** (`92.99%` accuracy).

## Quick Start
```bash
pip install -r requirements.txt
```
Use `src/dataset.py` and `src/evaluate.py` to ensure identical data splits and evaluation metrics across all models.
