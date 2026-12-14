# Crohn's Disease Lesion Classification in Video Capsule Endoscopy

Semester project for **Advanced Deep Learning** (ICLS, ZHAW, Autumn 2026).

**Authors:** Spyridon Margomenos, Rana Tabashiri Esfahani, Kai Aebli

We compare three ways of adapting pretrained vision models to classify Crohn's disease lesions in capsule endoscopy frames from the **CrohnIPI** dataset, and evaluate how far their predictions can be trusted using Grad-CAM explanations, MC-Dropout uncertainty and calibration.

| Task | Approach | Notebook |
|:---:|---|---|
| 1 | Supervised **ResNet-50** (He et al., 2016; ImageNet), with an ablation over class weighting and dropout | [`02_baseline_resnet50.ipynb`](notebooks/02_baseline_resnet50.ipynb) |
| 2 | **DINOv2 ViT-S/14** (Oquab et al., 2024): frozen backbone vs. full fine-tuning, calibration, selective prediction and Grad-CAM | [`03_dinov2_vit.ipynb`](notebooks/03_dinov2_vit.ipynb) |
| 3 | **SimCLR** (Chen et al., 2020) contrastive pretraining on unlabelled **Kvasir-Capsule** frames, then linear probe and fine-tuning on CrohnIPI | [`04_simclr_kvasir.ipynb`](notebooks/04_simclr_kvasir.ipynb) |

Notebook [`01_eda_and_split.ipynb`](notebooks/01_eda_and_split.ipynb) prepares the data and the shared split, and [`05_summary.ipynb`](notebooks/05_summary.ipynb) compares all tasks from their saved results.

## Key results

Test set (official fold 5, n = 696). Mean ± SD over 5 seeds where available; models were selected on the validation fold only.

| Model | Seeds | Accuracy | Balanced Acc. | Macro-F1 |
|---|:---:|:---:|:---:|:---:|
| ResNet-50, unweighted CE (Exp A, selected on validation) | 1 | 0.872 | 0.759 | 0.776 |
| ResNet-50, sqrt class weights + dropout (Exp C) | 1 | 0.865 | 0.750 | 0.757 |
| ResNet-50, Exp A recipe (ImageNet init, Task 3) | 5 | 0.857 ± 0.003 | 0.731 ± 0.010 | 0.746 ± 0.007 |
| DINOv2 ViT-S/14, frozen backbone + head | 5 | 0.745 ± 0.013 | 0.605 ± 0.020 | 0.606 ± 0.019 |
| DINOv2 ViT-S/14, linear probe | 1 | 0.764 | 0.633 | 0.629 |
| **DINOv2 ViT-S/14, fine-tuned** | 5 | **0.889 ± 0.009** | **0.790 ± 0.027** | **0.802 ± 0.024** |
| ResNet-50, ImageNet features, linear probe | 1 | 0.766 | 0.562 | 0.611 |
| ResNet-50, SimCLR (Kvasir-Capsule) features, linear probe | 1 | 0.774 | 0.585 | 0.617 |
| ResNet-50, SimCLR (Kvasir-Capsule) init + fine-tuning | 5 | 0.856 ± 0.005 | 0.734 ± 0.009 | 0.744 ± 0.007 |

- **Fine-tuned DINOv2 is the strongest model.** It is +0.056 macro-F1 above the five-seed ResNet-50 (paired block bootstrap 95% CI +0.033 to +0.088), with the largest per-class gains on Ulcer 3-10 mm, Oedema and Aphthoid Ulcer. The single ResNet-50 Exp A run (0.776) lies above all five re-runs of the same recipe (0.740 to 0.759), so the five-seed mean is the fairer ResNet-50 reference.
- **Fine-tuning matters more than the pretraining source.** Frozen features of all encoders (DINOv2, ImageNet ResNet-50, SimCLR ResNet-50) reach only 0.61 to 0.63 macro-F1.
- **SimCLR on Kvasir-Capsule did not help.** Frozen SimCLR features are about as good as ImageNet features overall (lower on Erythema, but that class has only 21 test frames), and after fine-tuning the two initialisations are indistinguishable (−0.002, CI −0.026 to +0.025). The contrastive task saturated within a few epochs at this small scale.
- **Uncertainty-based triage.** Referring the ~20% most uncertain frames to a physician raises macro-F1 on the remaining frames to about 0.87 (ResNet-50 Exp C) and 0.90 (DINOv2 fine-tuned). The deferred frames are mostly rare lesions.
- **Calibration.** The fine-tuned Task 1 and 2 models are over-confident (temperature T = 1.2 to 2.5, DINOv2 most); temperature scaling fitted on validation brings ECE down to 0.03 to 0.05.
- **Explanations.** Grad-CAM shows almost identical evidence regions for the ImageNet- and SimCLR-initialised ResNet-50; DINOv2's maps only partly overlap with them (qualitative, notebook 05, Section 7b).
- **Hardest classes.** Erythema and Ulcer 3-10 mm.

Full tables, per-class results, paired statistical tests and limitations are in [`05_summary.ipynb`](notebooks/05_summary.ipynb).

<p align="center">
  <img src="results/summary/summary_macro_f1_comparison.png" width="80%" alt="Test macro-F1 per model">
</p>

## Data

**CrohnIPI** ([Zenodo record 14616507](https://zenodo.org/records/14616507), Vallée et al., 2020): 3,484 labelled 320×320 RGB frames from small-bowel capsule endoscopy, in 7 classes with a ~17× imbalance.

| Class | Normal | Erythema | Oedema | Aphthoid Ulcer | Ulcer 3-10 mm | Ulcer >10 mm | Stenosis |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Frames | 2,124 | 125 | 149 | 251 | 408 | 297 | 130 |

**Split.** All models use the same split, built from the official folds and stored in [`data/splits/crohn_splits.csv`](data/splits/crohn_splits.csv): folds 1-3 for training (2,091 frames), fold 4 for validation (697) and fold 5 for testing (696).

**Kvasir-Capsule** ([OSF](https://osf.io/dv2ag/), Smedsrud et al., 2021): used only as unlabelled frames for SimCLR pretraining in Task 3.

> **Note on leakage.** CrohnIPI has no patient ids and its folds appear to be assigned per image: 92% of test frames have a same-label training frame within two frame numbers, so training usually contains other views of the same lesion (pixel-level near-duplicates are rare, about 2%; see notebook 01, Section 4b). Absolute scores are therefore likely optimistic. The comparison between models remains fair because every model uses the same split.

## Repository structure

```text
crohn-vce-adl/
├── data/
│   └── splits/crohn_splits.csv      # Shared split (train: folds 1-3, val: fold 4, test: fold 5)
├── notebooks/
│   ├── 01_eda_and_split.ipynb       # Download, data checks, class balance, split, shared src/ code
│   ├── 02_baseline_resnet50.ipynb   # Task 1: ResNet-50 ablation, Grad-CAM, MC-Dropout
│   ├── 03_dinov2_vit.ipynb          # Task 2: DINOv2 frozen vs fine-tuned, calibration, selective prediction
│   ├── 04_simclr_kvasir.ipynb       # Task 3: SimCLR on Kvasir-Capsule, linear probe and fine-tuning
│   └── 05_summary.ipynb             # Comparison of all tasks from saved results, Grad-CAM across backbones (no training)
├── src/
│   ├── dataset.py                   # Dataset, transforms, DataLoaders, class weights
│   ├── evaluate.py                  # Metrics (accuracy, balanced accuracy, macro/weighted F1), confusion matrices
│   └── simclr.py                    # Two-view dataset for SimCLR pretraining
├── results/
│   ├── eda/                         # Class distribution and sample frames
│   ├── resnet50/                    # Task 1 metrics, confusion matrices, Grad-CAM, MC-Dropout
│   ├── dinov2/                      # Task 2 per-seed metrics and predictions, statistics, figures
│   ├── simclr/                      # Task 3 metrics, predictions, figures and discussion
│   └── summary/                     # Cross-task tables and figures from notebook 05 (incl. Grad-CAM comparison)
└── requirements.txt
```

## Getting started

```bash
git clone https://github.com/RaanaT1375/crohn-vce-adl.git
cd crohn-vce-adl
pip install -r requirements.txt
```

Each notebook has an **Open in Colab** badge at the top and can also be run locally with Jupyter.

1. **`01_eda_and_split`** downloads CrohnIPI into `data/raw/` and writes the split and the shared `src/` modules. The split is already committed, so this step is only needed to reproduce it.
2. **`02`, `03` and `04`** can each be run on their own. They download the images if missing, train, and write all outputs to their own folder under `results/`. A GPU is needed (all tasks were last run on an 8 GB laptop GPU). Notebook 04 also downloads the Kvasir-Capsule labelled images (47,238 frames); setting the environment variable `SIMCLR_SMOKE=1` runs a quick pipeline check instead of the full experiment. `RESNET_SMOKE=1` and `DINOV2_SMOKE=1` do the same for notebooks 02 and 03. Finished runs are saved under `checkpoints/` and reloaded on a rerun instead of retrained.
3. **`05_summary`** reads `results/` and runs on a CPU in about a minute. The Grad-CAM comparison (Section 7b) also loads the seed-42 checkpoints of the three fine-tuned models from `checkpoints/`; without them, it shows the saved figure. Rerun it after any task notebook to refresh the comparison.

**Shared code.** All models load data through `src/dataset.py` and are scored with `src/evaluate.py`, so they use the same split, preprocessing and metrics. Raw images (`data/raw/`) and model checkpoints (`*.pth`, `*.ckpt`) are not tracked; all other outputs are committed.

## Methods at a glance

- **Metrics.** Macro-F1 is the primary metric because of the class imbalance; balanced accuracy, accuracy and weighted F1 are also reported. Model selection uses validation macro-F1 only, and each test evaluation is run once.
- **Explainability.** Grad-CAM (Selvaraju et al., 2017) on the last convolutional block (ResNet-50, also comparing ImageNet and SimCLR initialisation) and on the last transformer block (DINOv2). Notebook 05 compares the three fine-tuned backbones (ResNet-50 with ImageNet or SimCLR initialisation, DINOv2) on the same six lesion frames.
- **Uncertainty and calibration.** MC-Dropout (Gal & Ghahramani, 2016; T = 30) with predictive entropy; ECE and NLL for every fine-tuned model, temperature scaling (Guo et al., 2017) for Tasks 1 and 2, and for DINOv2 a validation-calibrated selective-prediction threshold.
- **Statistics.** DINOv2 and SimCLR runs use five seeds; notebooks 03 and 05 report seed confidence intervals and paired block-bootstrap intervals over test images.

## Limitations

- Image-level folds (no patient ids), so test scores are probably optimistic.
- One test fold with as few as 21 Erythema and 23 Stenosis frames, so differences below ~0.02 macro-F1 are within noise.
- The ResNet-50 ablation in Task 1 uses a single seed.
- Each task tuned its own training recipe, so comparisons are between full pipelines rather than single factors.
- No external validation on other capsule devices or hospitals.

## References

- Vallée, R., et al. (2020). CrohnIPI: An endoscopic image database for the evaluation of automatic Crohn's disease lesions recognition algorithms. *Proc. SPIE 11317*. https://doi.org/10.1117/12.2543584
- Smedsrud, P. H., et al. (2021). Kvasir-Capsule, a video capsule endoscopy dataset. *Scientific Data, 8*, 142.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
- Oquab, M., et al. (2024). DINOv2: Learning robust visual features without supervision. *TMLR*. arXiv:2304.07193.
- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). A simple framework for contrastive learning of visual representations. *ICML*. arXiv:2002.05709.
- Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation. *ICML*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
