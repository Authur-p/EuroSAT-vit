# Vision Transformers for Low-Label EuroSAT Land-Cover Classification

**How well does a pre-trained Vision Transformer classify satellite images when labels are scarce, and does it stay reliable when the images are degraded?**

This repository contains the full pipeline, results and figures for a ViT-B/16 trained on [EuroSAT](https://github.com/phelber/EuroSAT) (RGB) at four label budgets, with per-budget hyperparameter tuning and a robustness study on distorted test images. It is the Vision Transformer part (model M5) of a group project for the MSc module CS826 Deep Learning at the University of Strathclyde.

---

## Key findings

- **Few labels go a long way.** With only 162 labelled images (1% of the training split), the fine-tuned ViT reaches **92.98%** test accuracy. Using all 16,200 labels raises this to **98.58%**.
- **Most of the gain comes early.** Going from 1% to 5% of the labels adds 3.1 points; going from 20% to 100% adds only 0.8.
- **Fine-tuning beats a frozen backbone at every budget**, even with 162 images. ImageNet features need adapting to overhead imagery.
- **The best learning rate depends on the budget:** 1 × 10⁻⁴ at 1% and 5%, 1 × 10⁻⁵ at 20% and 100%.
- **More labels did not make the model more robust.** Clean accuracy rises from 93% to 99% across budgets, but mean accuracy on the distorted test sets stays at 56–59%. Gaussian noise is by far the most damaging distortion.

## Results

### Clean test set (mean ± std over 3 seeds)

| Label budget | Training images | Learning rate | Accuracy (%) | Macro-F1 (%) | Training time per run |
|---|---|---|---|---|---|
| 1% | 162 | 1 × 10⁻⁴ | 92.98 ± 1.29 | 92.72 ± 1.40 | 8.6 min |
| 5% | 810 | 1 × 10⁻⁴ | 96.11 ± 0.21 | 96.02 ± 0.18 | 17.5 min |
| 20% | 3,240 | 1 × 10⁻⁵ | 97.77 ± 0.16 | 97.72 ± 0.16 | 20.4 min |
| 100% | 16,200 | 1 × 10⁻⁵ | 98.58 ± 0.03 | 98.54 ± 0.03 | 41.2 min |

### Robustness to test-time distortions (mean accuracy %, 3 seeds)

| Test set | 1% | 5% | 20% | 100% |
|---|---|---|---|---|
| Clean | 92.98 | 96.11 | 97.77 | 98.58 |
| Gaussian noise (mean of 3 strengths) | 36.45 | 35.98 | 37.36 | 39.40 |
| Gaussian blur (mean of 3 strengths) | 73.79 | 71.68 | 68.57 | 72.29 |
| Contrast reduction (mean of 3 strengths) | 61.95 | 62.51 | 62.73 | 65.74 |
| **All 9 distorted sets** | **57.40** | **56.72** | **56.22** | **59.14** |

![Robustness to distortions](vit_e3_robustness.png)

<details>
<summary><b>More figures</b></summary>

**Training and validation loss**
![Learning curves](vit_learning_curves.png)

**Confusion matrices (row-normalised, 3 seeds summed)**
![Confusion matrices](vit_confusion_matrices.png)

**Per-class F1**
![Per-class F1](vit_per_class_f1.png)

**Hyperparameter grid (best validation loss per setting)**
![Tuning heatmap](vit_grid_heatmap.png)

</details>

---

## Method

### Data
- **Dataset:** EuroSAT RGB, 27,000 Sentinel-2 patches of 64 × 64 pixels in 10 land-cover classes, loaded with `torchvision.datasets.EuroSAT`.
- **Split:** stratified 60 / 20 / 20 (16,200 train / 5,400 validation / 5,400 test), `random_state=42`.
- **Label budgets:** 1%, 5%, 20% and 100% of the training split. The subsets are stratified, nested (1% ⊂ 5% ⊂ 20% ⊂ 100%) and re-drawn for each seed.
- **Pre-processing:** bicubic resize from 64 × 64 to 224 × 224, then ImageNet mean/std normalisation.
- **Augmentation (training only):** random horizontal and vertical flips, and rotations by exact multiples of 90°.

### Model
- **ViT-B/16** from torchvision with ImageNet-1k weights (`IMAGENET1K_V1`), 85.8M parameters.
- The 1000-class head is replaced by a new `Linear(768 → 10)` layer.
- Two transfer modes are compared: **fine-tuned** (all weights train) and **frozen** (only the 7,690-parameter head trains).

### Training

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimiser | Adam (compared once against SGD with momentum 0.9) |
| Batch size | 64 |
| Max epochs / validation every | 300 / 10 (1%), 80 / 4 (5%), 30 / 1 (20%), 20 / 1 (100%) |
| Early stopping | 5 validation checks without improvement in validation loss; best checkpoint reloaded |
| Seeds | 0, 1, 2 |

Epoch caps differ by budget because one epoch is only 3 weight updates at 1% but 254 at 100%.

### Experiments
1. **Tuning grid (E2):** 8 settings at each budget (fine-tuned or frozen × 2 learning rates × augmentation on/off), seed 0, validation set only.
2. **Optimiser check:** Adam vs SGD at 100%.
3. **Final runs (E1):** the best setting per budget, trained with 3 seeds and tested once.
4. **Robustness (E3):** all 12 final models tested, without retraining, on the clean test set and 9 distorted copies of it:

   | Distortion | Strengths |
   |---|---|
   | Gaussian noise (σ) | 0.04, 0.12, 0.18 |
   | Gaussian blur (σ) | 0.5, 1.0, 1.5 |
   | Contrast reduction (c) | 0.4, 0.3, 0.2 |

The test set is never used for any choice of settings, early stopping or checkpoint selection.

---

## Repository structure

```
.
├── ViT_EuroSAT_clean.ipynb               # Full pipeline with saved outputs (start here)
├── vit_grid_b{0.01,0.05,0.2,1.0}.json    # E2 tuning grid: 8 runs per budget
├── vit_optimizer_check.json              # Adam vs SGD check
├── vit_results_finetune_lr1e-4_aug.json  # Training results of the 1% and 5% final models
├── vit_final_b{0.01,0.05,0.2,1.0}.json   # E1 final results: 3 seeds per budget, full test metrics
├── vit_robustness.json                   # E3: 12 models × 10 test sets
├── *.png                                 # Figures
├── pyproject.toml, uv.lock               # Environment
└── README.md
```

The notebook is organised in numbered sections (setup, data, model, training functions, configuration, E2, optimiser check, E1, analysis, E3). Every cell keeps the output of the original run, so all results can be checked without re-running anything.

## Getting started

### Requirements
- [uv](https://docs.astral.sh/uv/)
- An NVIDIA GPU. The project uses the CUDA 13.0 build of PyTorch; the original runs used an RTX 5070 Ti Laptop GPU (12 GB).

### Install

```bash
git clone https://github.com/Authur-p/EuroSAT-vit.git
cd EuroSAT-vit
uv sync
```

Then open `ViT_EuroSAT_clean.ipynb` and select the project's `.venv` kernel. EuroSAT downloads automatically into `data/eurosat` on first run.

### Reproduce the figures and tables only
Run Section 1 (setup), then Section 9 (analysis). These cells read only the saved JSON files and finish in seconds.

### Re-run the experiments
Sections 6–8 re-run the tuning grid, the optimiser check and the 20% and 100% final runs (about 12.5 hours on the GPU above); the 1% and 5% final models are loaded from the release (section 8.2). Section 10.5 runs the robustness tests (about 40 minutes). Results may differ slightly from the saved ones because of GPU non-determinism.

## Trained models

The 12 final models (about 343 MB each) are attached to the [**v1.0 release**](https://github.com/Authur-p/EuroSAT-vit/releases/tag/v1.0).

| Budget | Files |
|---|---|
| 1% | `vit_best_b0.01_seed0.pt`, `vit_best_b0.01_seed1.pt`, `vit_best_b0.01_seed2.pt` |
| 5% | `vit_best_b0.05_seed0.pt`, `vit_best_b0.05_seed1.pt`, `vit_best_b0.05_seed2.pt` |
| 20% | `vit_final_b0.2_seed0.pt`, `vit_final_b0.2_seed1.pt`, `vit_final_b0.2_seed2.pt` |
| 100% | `vit_final_b1.0_seed0.pt`, `vit_final_b1.0_seed1.pt`, `vit_final_b1.0_seed2.pt` |

To use them with the notebook, put the `vit_final_*` files in the repository folder, and the `vit_best_*` files in a folder named `vit_results_finetune_lr1e-4_aug` **next to** the repository folder.

To load one model on its own:

```python
import torch, torch.nn as nn
from torchvision.models import vit_b_16

model = vit_b_16()
model.heads.head = nn.Linear(768, 10)
model.load_state_dict(torch.load("vit_final_b1.0_seed0.pt", map_location="cpu"))
model.eval()
```

Class order (label 0–9): AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake. Inputs must be resized to 224 × 224 (bicubic) and normalised with the ImageNet mean and standard deviation.

## Limitations

- **RGB only:** the model uses 3 of EuroSAT's 13 spectral bands.
- **Random split:** neighbouring patches can appear in both training and test, which may inflate accuracy.
- **Tuning on one seed:** the tuning grid used seed 0 only, and some winners were close calls.
- **Full validation set:** tuning used all 5,400 validation images, which is optimistic for a true low-label setting.
- **Limited distortions:** robustness covers three synthetic distortions; real haze, cloud and compression were not tested.

## References

- P. Helber, B. Bischke, A. Dengel and D. Borth, "EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification," *IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.*, 2019.
- A. Dosovitskiy *et al.*, "An image is worth 16x16 words: Transformers for image recognition at scale," *ICLR*, 2021.
- D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," *ICLR*, 2019.

## Acknowledgements

Developed for CS826 Deep Learning, University of Strathclyde (2026), as part of a five-model group comparison. The distortion design follows the group's shared robustness template.

## Author

**Daniel Opeyemi**, MSc Machine Learning & Deep Learning, University of Strathclyde
[GitHub](https://github.com/Authur-p) · [LinkedIn](https://linkedin.com/in/daniel-opeyemi-i) · [Portfolio](https://authur-p.github.io)
