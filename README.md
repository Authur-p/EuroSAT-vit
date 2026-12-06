# Vision Transformers for Low-Label EuroSAT Land-Cover Classification

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C?logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-0.29.1-EE4C2C)
![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white)
![uv](https://img.shields.io/badge/env-uv-DE5FE9)

**How well does an ImageNet-pre-trained Vision Transformer classify satellite images when only a few labels are available, and does it stay reliable when the images are degraded?**

This repository contains the complete pipeline, results, trained models and figures for **ViT-B/16** on the RGB version of **EuroSAT** (27,000 Sentinel-2 image patches, 10 land-cover classes). The model is trained at four label budgets (1%, 5%, 20% and 100% of the training split), tuned separately at each budget, evaluated over three seeds, and stress-tested on nine distorted versions of the test set.

It is the Vision Transformer component (model M5) of a five-model group comparison for the MSc module **CS826 Deep Learning** at the **University of Strathclyde**.

---

## Contents

1. [Key findings](#key-findings)
2. [Results](#results)
   - [Final models (E1)](#1-final-models-e1)
   - [Per-class performance](#2-per-class-performance)
   - [Hyperparameter tuning (E2)](#3-hyperparameter-tuning-e2)
   - [Robustness to distortions (E3)](#4-robustness-to-distortions-e3)
3. [Method](#method)
4. [Repository structure](#repository-structure)
5. [Getting started](#getting-started)
6. [Trained models](#trained-models)
7. [Limitations](#limitations)
8. [References](#references)
9. [Citation](#citation)

---

## Key findings

| | Finding |
|---|---|
| 📉 **Low-label accuracy** | With only **162 labelled images** (1%), the fine-tuned ViT reaches **92.98%** test accuracy; with all 16,200 labels it reaches **98.58%**. |
| ⚡ **Diminishing returns** | Going from 1% to 5% of the labels adds **+3.13** points; going from 20% to 100% adds only **+0.81**. |
| 🔓 **Fine-tune, don't freeze** | Full fine-tuning beats a frozen backbone at **every** budget, including 1% (validation accuracy 93.50% vs 86.91%). |
| 🎚️ **The best learning rate depends on the budget** | 1 × 10⁻⁴ wins at 1% and 5%; 1 × 10⁻⁵ wins at 20% and 100%. Keeping 1 × 10⁻⁴ at the large budgets costs about **0.9 points** of test accuracy. |
| 🌫️ **More labels ≠ more robustness** | Clean accuracy rises from 93% to 99% with more labels, but mean accuracy on the 9 distorted test sets stays at **56–59%** at every budget. Gaussian noise is the most damaging distortion. |

---

## Results

All test results are the **mean ± sample standard deviation over 3 seeds** (0, 1, 2). Each seed also draws its own label subset. The test set (5,400 images) was used once per final model and never for any tuning decision.

### 1. Final models (E1)

**Winning setting per budget** (selected on validation loss in the tuning grid, Section 3):

| Budget | Training images | Winning setting | Test accuracy (%) | Macro-F1 (%) | Accuracy per seed (%) | Epochs run | Time per run |
|---|---|---|---|---|---|---|---|
| **1%** | 162 | Fine-tuned · Adam · LR 1 × 10⁻⁴ · augmentation | **92.98 ± 1.29** | 92.72 ± 1.40 | 93.46 / 91.52 / 93.96 | 70–80 | 8.6 min |
| **5%** | 810 | Fine-tuned · Adam · LR 1 × 10⁻⁴ · augmentation | **96.11 ± 0.21** | 96.02 ± 0.18 | 96.30 / 95.89 / 96.15 | 36–60 | 17.5 min |
| **20%** | 3,240 | Fine-tuned · Adam · LR 1 × 10⁻⁵ · augmentation | **97.77 ± 0.16** | 97.72 ± 0.16 | 97.63 / 97.74 / 97.94 | 19–25 | 20.4 min |
| **100%** | 16,200 | Fine-tuned · Adam · LR 1 × 10⁻⁵ · augmentation | **98.58 ± 0.03** | 98.54 ± 0.03 | 98.57 / 98.61 / 98.56 | 12–14 | 41.2 min |

- **Seed spread shrinks with more labels** (±1.29 at 1% → ±0.03 at 100%). With 162 images, *which* images are drawn matters a lot.
- **Accuracy and macro-F1 stay within 0.3 points** at every budget, so no class is being ignored.
- **No final run reached its epoch cap**: every final model was stopped by early stopping on validation loss.
- For comparison, Dimitrovski *et al.* report 98.72% for ViT-B/16 on EuroSAT RGB with all labels.

**Training and validation loss** (one line per seed, log scale). At 1%, training loss collapses to about 0.002 by epoch 10 while validation loss stays near 0.2, so the model memorises the 162 images almost immediately. The gap narrows as the budget grows.

![Learning curves](vit_learning_curves.png)

### 2. Per-class performance

**F1 score per class** (mean of 3 seeds):

| Class | 1% | 5% | 20% | 100% | Gain 1% → 100% |
|---|---|---|---|---|---|
| AnnualCrop | 0.924 | 0.954 | 0.974 | 0.985 | +0.061 |
| Forest | 0.961 | 0.978 | 0.991 | 0.994 | +0.033 |
| HerbaceousVegetation | 0.904 | 0.934 | 0.956 | 0.971 | +0.067 |
| Highway | 0.925 | 0.958 | 0.975 | 0.985 | +0.060 |
| Industrial | 0.959 | 0.985 | 0.990 | 0.993 | +0.034 |
| Pasture | 0.894 | 0.947 | 0.969 | 0.977 | +0.083 |
| PermanentCrop | **0.880** | 0.922 | 0.952 | **0.970** | +0.090 |
| Residential | 0.973 | 0.986 | 0.991 | 0.994 | +0.021 |
| River | **0.879** | 0.952 | 0.978 | 0.986 | **+0.107** |
| SeaLake | 0.973 | 0.985 | 0.995 | 0.999 | +0.026 |

- **Easy classes barely need labels:** SeaLake, Residential and Forest already score ≥ 0.96 at 1%.
- **Hard classes gain the most:** River (+10.7 points) gains 7.3 of those between 1% and 5% alone.
- **Main confusions at 1%:** PermanentCrop → HerbaceousVegetation (9.6%), PermanentCrop → AnnualCrop (4.3%), River → Highway (4.3%) and Highway → River (3.7%). River and Highway are both long thin structures at 64 × 64 px.
- **At 100%**, every confusion is ≤ 2%, and the remaining errors are mostly among the vegetation classes.

![Per-class F1](vit_per_class_f1.png)

![Confusion matrices](vit_confusion_matrices.png)

### 3. Hyperparameter tuning (E2)

Eight settings were compared at every budget (seed 0, validation set only): **fine-tuned** (LR 1 × 10⁻⁴ or 1 × 10⁻⁵) or **frozen backbone** (LR 1 × 10⁻² or 1 × 10⁻³), each with augmentation on or off.

**Winner and runner-up per budget** (validation accuracy is that of the saved, lowest-loss checkpoint):

| Budget | Winner | Val loss | Val acc (%) | Runner-up | Val loss | Val acc (%) | Gap |
|---|---|---|---|---|---|---|---|
| 1% | Fine-tuned, 1 × 10⁻⁴, aug | 0.198 | 93.50 | Fine-tuned, 1 × 10⁻⁵, aug † | 0.202 | 93.67 | 0.004 |
| 5% | Fine-tuned, 1 × 10⁻⁴, aug | 0.115 | 96.41 | Fine-tuned, 1 × 10⁻⁵, aug | 0.118 | 96.28 | 0.003 |
| 20% | Fine-tuned, 1 × 10⁻⁵, aug | 0.079 | 97.50 | Fine-tuned, 1 × 10⁻⁵, no aug | 0.083 | 97.59 | 0.004 |
| 100% | Fine-tuned, 1 × 10⁻⁵, aug | 0.044 | 98.78 | Fine-tuned, 1 × 10⁻⁵, no aug | 0.057 | 98.44 | 0.013 |

† reached its epoch cap and may still have been improving.

**Fine-tuned vs frozen backbone** (best of each, validation set):

| Budget | Fine-tuned: val loss / acc | Frozen: val loss / acc | Frozen loss ÷ fine-tuned loss |
|---|---|---|---|
| 1% | 0.198 / 93.50% | 0.394 / 86.91% | 1.99× |
| 5% | 0.115 / 96.41% | 0.215 / 93.06% | 1.87× |
| 20% | 0.079 / 97.50% | 0.147 / 94.93% | 1.87× |
| 100% | 0.044 / 98.78% | 0.100 / 96.76% | 2.27× |

What the grid shows:
- **Fine-tuning wins at every budget.** ImageNet features from everyday photos do not transfer fully to overhead imagery, so even 162 images are enough to make adapting the backbone worthwhile.
- **The best learning rate shifts with the budget.** Using the 1 × 10⁻⁵ setting at small budgets costs little, but keeping 1 × 10⁻⁴ at large budgets is costly. The fixed-1 × 10⁻⁴ baselines scored **96.81 ± 0.45%** (20%) and **97.65 ± 0.29%** (100%) on the test set, **0.96 and 0.93 points below** the retuned models.
- **Augmentation helps in 13 of 16 setting pairs** and is part of every winner.
- **Choosing by validation loss matters:** at 1% and 20%, the runner-up has the *higher* validation accuracy, so ranking by accuracy would have picked a different setting.
- **Optimiser check (100%):** Adam reached a best validation loss of **0.0440** against **0.0517** for SGD (momentum 0.9, LR 1 × 10⁻³), so Adam was kept.

![Tuning heatmap](vit_grid_heatmap.png)

### 4. Robustness to distortions (E3)

All 12 final models were tested, **without retraining**, on the clean test set and 9 distorted copies of it (120 evaluations). Test accuracy (%) is the mean ± std over 3 seeds:

| Test set | 1% | 5% | 20% | 100% |
|---|---|---|---|---|
| **Clean** | **92.98 ± 1.29** | **96.11 ± 0.21** | **97.77 ± 0.16** | **98.58 ± 0.03** |
| Gaussian noise σ = 0.04 | 59.46 ± 2.15 | 60.90 ± 4.65 | 59.69 ± 6.27 | 63.94 ± 1.88 |
| Gaussian noise σ = 0.12 | 29.00 ± 6.07 | 27.36 ± 4.34 | 28.93 ± 5.19 | 31.44 ± 2.83 |
| Gaussian noise σ = 0.18 | 20.90 ± 5.34 | 19.68 ± 2.35 | 23.46 ± 2.48 | 22.81 ± 1.37 |
| Gaussian blur σ = 0.5 | 92.09 ± 1.66 | 94.87 ± 0.04 | 96.60 ± 0.20 | 97.37 ± 0.13 |
| Gaussian blur σ = 1.0 | 76.12 ± 2.58 | 72.35 ± 2.25 | 68.13 ± 4.55 | 72.44 ± 2.68 |
| Gaussian blur σ = 1.5 | 53.18 ± 5.97 | 47.81 ± 2.51 | 40.98 ± 6.39 | 47.07 ± 3.87 |
| Contrast c = 0.4 | 77.83 ± 4.24 | 82.31 ± 2.61 | 81.88 ± 0.66 | 85.69 ± 1.27 |
| Contrast c = 0.3 | 64.60 ± 4.25 | 65.42 ± 4.58 | 66.31 ± 3.18 | 68.95 ± 2.18 |
| Contrast c = 0.2 | 43.41 ± 3.07 | 39.81 ± 5.14 | 39.99 ± 3.83 | 42.59 ± 3.00 |
| **Mean of 9 distorted sets** | **57.40** | **56.72** | **56.22** | **59.14** |
| Share of clean accuracy kept | 61.7% | 59.0% | 57.5% | 60.0% |

![Robustness to distortions](vit_e3_robustness.png)

What the robustness tests show:
- **More labels improve clean accuracy, not robustness.** The four budgets are spread out on clean data and bunch together under distortion.
- **Noise is the most damaging distortion.** Even the weakest noise (σ = 0.04) drops accuracy to 59–64%; at σ = 0.18 only about twice chance level (10%) remains.
- **Mild blur is almost harmless** (−0.9 to −1.2 points at σ = 0.5). At σ = 1.5, the 1% models are the *most* robust (53.2% vs 41.0% at 20%).
- **Errors collapse onto a few classes, in opposite directions.** Under noise, predictions shift to textured classes (Forest, Residential). Under blur and low contrast, they shift to smooth classes (SeaLake, AnnualCrop, HerbaceousVegetation). This suggests the model relies heavily on fine texture.
- **Seeds disagree far more under distortion** (up to ±6 points, against at most ±1.3 on clean data).
- Training augmentation was **geometric only** (flips and rotations), so none of these distortions was seen during training.

<details>
<summary><b>Example distorted images</b> (one per class, mild → strong)</summary>

![Noise examples](vit_e3_examples_noise.png)
![Blur examples](vit_e3_examples_blur.png)
![Contrast examples](vit_e3_examples_contrast.png)

</details>

---

## Method

### Data
| | |
|---|---|
| **Dataset** | EuroSAT RGB: 27,000 Sentinel-2 patches, 64 × 64 px, 10 classes, via `torchvision.datasets.EuroSAT` |
| **Split** | Stratified 60 / 20 / 20 → 16,200 train / 5,400 validation / 5,400 test (`random_state=42`) |
| **Label budgets** | 1%, 5%, 20%, 100% of the training split = 162 / 810 / 3,240 / 16,200 images |
| **Subsets** | Stratified per class, nested (1% ⊂ 5% ⊂ 20% ⊂ 100%), re-drawn for every seed; checked for no overlap with validation or test |
| **Pre-processing** | Bicubic resize 64 → 224 px (no crop), ImageNet mean/std normalisation |
| **Augmentation** | Training only: random horizontal and vertical flips, plus a rotation by exactly 0°, 90°, 180° or 270° |

![Training augmentation](vit_train_augmentation.png)

### Model
- **ViT-B/16** (torchvision, ImageNet-1k weights `IMAGENET1K_V1`): 196 patch tokens of 16 × 16 px plus a class token, then 12 Transformer encoder layers (12 attention heads, embedding size 768, MLP size 3072).
- The 1000-class head is replaced with a new **`Linear(768 → 10)`**.
- **Fine-tuned mode:** all 85,806,346 parameters train. **Frozen mode:** only the 7,690-parameter head trains.

### Training
| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimiser | Adam (SGD with momentum 0.9 tested once) |
| Batch size | 64 |
| Learning rate | Tuned per budget (Section 3) |
| Max epochs / validation every | 300 / 10 (1%) · 80 / 4 (5%) · 30 / 1 (20%) · 20 / 1 (100%) |
| Early stopping | Stop after 5 validation checks without a lower validation loss; reload the best checkpoint |
| Seeds | 0, 1, 2 |
| Hardware | NVIDIA RTX 5070 Ti Laptop GPU (12 GB) |

The training length differs per budget because one epoch is only **3 weight updates at 1% but 254 at 100%**. A shared 20-epoch limit would give the 1% models just 60 updates against 5,080.

### Experiments
| Stage | What | Runs |
|---|---|---|
| **E2** tuning grid | 8 settings × 4 budgets, seed 0, validation only | 32 |
| Optimiser check | Adam vs SGD at 100% | 1 |
| **E1** final runs | Winning setting per budget × 3 seeds, tested once | 12 |
| **E3** robustness | 12 final models × (clean + 9 distorted test sets), no retraining | 120 evaluations |

**E3 distortions** (applied to the 64 × 64 test images, before resizing; strengths follow the group's shared template, based on Hendrycks & Dietterich):

| Distortion | Strengths | Definition (pixels in [0, 1]) |
|---|---|---|
| Gaussian noise | σ = 0.04, 0.12, 0.18 | x′ = clip(x + n), n Gaussian with standard deviation σ |
| Gaussian blur | σ = 0.5, 1.0, 1.5 | Gaussian kernel of size 2⌈4σ⌉ + 1 |
| Contrast reduction | c = 0.4, 0.3, 0.2 | x′ = clip(c(x − μ) + μ), μ = per-image, per-channel mean |

**Metrics:** accuracy, macro-F1, per-class F1 and confusion matrices; per-image predictions are saved for paired significance tests (McNemar).

---

## Repository structure

```
EuroSAT-vit/
├── ViT_EuroSAT_clean.ipynb                # Full pipeline with saved outputs (start here)
│
├── vit_grid_b0.01.json  … b1.0.json       # E2: 8 tuning runs per budget (settings, history, best val loss)
├── vit_optimizer_check.json               # Adam vs SGD check
├── vit_results_finetune_lr1e-4_aug.json   # Training runs behind the 1% and 5% final models
├── models/                               # The 12 trained .pt files go here (notebook 1.3 downloads them; not tracked by git)
├── vit_final_b0.01.json … b1.0.json       # E1: 3 seeds per budget with full test metrics
├── vit_robustness.json                    # E3: 12 models × 10 test sets
│
├── vit_learning_curves.png                # Train/val loss per budget and seed
├── vit_confusion_matrices.png             # Row-normalised confusion matrices
├── vit_per_class_f1.png                   # Per-class F1 by budget
├── vit_grid_heatmap.png                   # E2 tuning results
├── vit_train_augmentation.png             # Augmentation examples
├── vit_e3_robustness.png                  # E3 accuracy vs distortion strength
├── vit_e3_examples_{noise,blur,contrast}.png
│
├── pyproject.toml, uv.lock, .python-version
└── README.md
```

**Notebook sections:** 1 Setup · 2 Data · 3 Model · 4 Training and evaluation functions · 5 Experiment configuration · 6 E2 tuning grid · 7 Optimiser check · 8 E1 final runs · 9 Results and analysis · 10 E3 robustness. Every cell keeps the output of the original run, so every number above can be checked in the notebook without re-running anything.

**Result files:** each entry in `vit_final_*.json` holds `budget`, `seed`, `n_train`, `lr`, `freeze`, `augmentation`, `optimizer`, `epochs_run`, `best_val_loss`, `train_time_s`, the full training `history`, and `test_metrics` (accuracy, macro_f1, per_class_f1, confusion_matrix, predictions).

---

## Getting started

### Requirements
- [uv](https://docs.astral.sh/uv/) (Python 3.12 is installed automatically)
- An NVIDIA GPU with a recent driver (the environment uses the CUDA 13.0 build of PyTorch)

### Install
```bash
git clone https://github.com/Authur-p/EuroSAT-vit.git
cd EuroSAT-vit
uv sync
```
Open `ViT_EuroSAT_clean.ipynb` in VS Code or Jupyter and select the project's `.venv` kernel. EuroSAT (about 90 MB) downloads automatically into `data/eurosat` on first run.

### Reproduce the tables and figures (seconds)
Run **Section 1**, then **Section 9**. These cells only read the saved JSON files. For the E3 summary, also run 2.1, 10.1 and 10.2, then 10.7–10.8.

### Re-run the experiments (hours)
| Section | What | Approx. time* |
|---|---|---|
| 6 | E2 tuning grid (32 runs) | 8.5 h |
| 7 | Optimiser check | 1 h |
| 8.1 | E1 final runs for 20% and 100% | 3.1 h |
| 8.2 | Re-test of the 1% and 5% final models (needs the release files) | minutes |
| 10.5 | E3 robustness (120 evaluations) | 40 min |

\*On an RTX 5070 Ti Laptop GPU. GPU non-determinism means re-runs can differ slightly from the saved results.

---

## Trained models

The 12 final models (PyTorch `state_dict`s, about 343 MB each) are attached to the **[v1.0 release](https://github.com/Authur-p/EuroSAT-vit/releases/tag/v1.0)**.

| Budget | Setting | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| 1% | Fine-tuned, LR 1 × 10⁻⁴ | `vit_best_b0.01_seed0.pt` (93.46%) | `vit_best_b0.01_seed1.pt` (91.52%) | `vit_best_b0.01_seed2.pt` (93.96%) |
| 5% | Fine-tuned, LR 1 × 10⁻⁴ | `vit_best_b0.05_seed0.pt` (96.30%) | `vit_best_b0.05_seed1.pt` (95.89%) | `vit_best_b0.05_seed2.pt` (96.15%) |
| 20% | Fine-tuned, LR 1 × 10⁻⁵ | `vit_final_b0.2_seed0.pt` (97.63%) | `vit_final_b0.2_seed1.pt` (97.74%) | `vit_final_b0.2_seed2.pt` (97.94%) |
| 100% | Fine-tuned, LR 1 × 10⁻⁵ | `vit_final_b1.0_seed0.pt` (98.57%) | `vit_final_b1.0_seed1.pt` (98.61%) | `vit_final_b1.0_seed2.pt` (98.56%) |

*Percentages are clean test accuracy. The 1% and 5% models keep the name `vit_best_*` because their winning setting was identical to the earlier baseline runs; those saved models were re-tested rather than retrained (notebook Section 8.2).*

**Using them with the notebook:** run notebook section **1.3**, which downloads any missing models from the release into `models/` automatically (~4.1 GB). To do it by hand instead, download the 12 `.pt` files from the release and put them in the `models` folder (see [`models/README.md`](models/README.md)). The notebook loads and saves every model there (`MODEL_DIR = "models"`).

**Using a model on its own:**
```python
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import vit_b_16
from PIL import Image

CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]

model = vit_b_16()
model.heads.head = nn.Linear(768, 10)
model.load_state_dict(torch.load("vit_final_b1.0_seed0.pt", map_location="cpu"))
model.eval()

preprocess = T.Compose([
    T.ToTensor(),
    T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

image = preprocess(Image.open("patch.jpg").convert("RGB")).unsqueeze(0)
with torch.no_grad():
    print(CLASSES[model(image).argmax(1).item()])
```

---

## Limitations

- **RGB only:** the model uses 3 of EuroSAT's 13 spectral bands, because ImageNet weights expect RGB.
- **Random split:** neighbouring patches can fall in both training and test (spatial autocorrelation), which may inflate accuracy.
- **Tuning on one seed:** the grid used seed 0, and several winners were close calls (gaps of 0.003–0.004 in validation loss).
- **Epoch caps:** 7 of the 32 tuning runs reached their cap, mostly frozen-backbone runs, so those settings may be slightly under-estimated.
- **Full validation set:** tuning used all 5,400 validation images, which is optimistic for a genuine low-label setting.
- **Synthetic distortions only:** robustness was tested on noise, blur and contrast loss; real haze, cloud cover and compression were not tested.
- **One SGD configuration:** the optimiser comparison is indicative only.

---

## References

1. P. Helber, B. Bischke, A. Dengel and D. Borth, "EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification," *IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.*, vol. 12, no. 7, pp. 2217–2226, 2019.
2. A. Dosovitskiy *et al.*, "An image is worth 16x16 words: Transformers for image recognition at scale," in *Proc. ICLR*, 2021.
3. I. Dimitrovski, I. Kitanovski, D. Kocev and N. Simidjievski, "Current trends in deep learning for Earth observation: An open-source benchmark arena for image classification," *ISPRS J. Photogramm. Remote Sens.*, vol. 197, pp. 18–35, 2023.
4. D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in *Proc. ICLR*, 2019.
5. D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. ICLR*, 2015.
6. A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Proc. NeurIPS*, 2019.

---

## Citation

```bibtex
@misc{opeyemi2026eurosatvit,
  author       = {Daniel Opeyemi},
  title        = {Vision Transformers for Low-Label EuroSAT Land-Cover Classification},
  year         = {2026},
  howpublished = {\url{https://github.com/Authur-p/EuroSAT-vit}}
}
```

## Acknowledgements

Developed for **CS826 Deep Learning** at the University of Strathclyde (2026) as part of a group study comparing five models (a custom CNN, ResNet-50, EfficientNet, a prototypical network and this ViT) under limited labels. The robustness distortion design follows the group's shared template.

## Author

**Daniel Opeyemi**, MSc Machine Learning & Deep Learning, University of Strathclyde
[GitHub](https://github.com/Authur-p) · [LinkedIn](https://linkedin.com/in/daniel-opeyemi-i) · [Portfolio](https://authur-p.github.io)
