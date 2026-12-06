# Trained models

This folder holds the 12 trained ViT-B/16 models (PyTorch `state_dict`s, about 343 MB each, 4.1 GB in total). They are too large for git, so they are **not stored in the repository**. They are attached to the [**v1.0 release**](https://github.com/Authur-p/EuroSAT-vit/releases/tag/v1.0) instead.

## Getting them

**Automatically:** run section **1.3** of `ViT_EuroSAT_clean.ipynb`. It downloads any missing files into this folder.

**By hand:** download the 12 `.pt` files from the [release page](https://github.com/Authur-p/EuroSAT-vit/releases/tag/v1.0) and place them here, keeping their file names.

## Files

| Label budget | Setting | Files |
|---|---|---|
| 1% | Fine-tuned, LR 1 × 10⁻⁴ | `vit_best_b0.01_seed0.pt`, `vit_best_b0.01_seed1.pt`, `vit_best_b0.01_seed2.pt` |
| 5% | Fine-tuned, LR 1 × 10⁻⁴ | `vit_best_b0.05_seed0.pt`, `vit_best_b0.05_seed1.pt`, `vit_best_b0.05_seed2.pt` |
| 20% | Fine-tuned, LR 1 × 10⁻⁵ | `vit_final_b0.2_seed0.pt`, `vit_final_b0.2_seed1.pt`, `vit_final_b0.2_seed2.pt` |
| 100% | Fine-tuned, LR 1 × 10⁻⁵ | `vit_final_b1.0_seed0.pt`, `vit_final_b1.0_seed1.pt`, `vit_final_b1.0_seed2.pt` |

The 1% and 5% models keep the name `vit_best_*` because they come from the earlier baseline runs, whose setting matched the tuning winner (see notebook section 8.2).

When the folder is complete it should contain these 12 `.pt` files and this README. The `.pt` files stay out of git because `.gitignore` excludes `*.pt`.
