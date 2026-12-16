# Curvilinear Structure Segmentation with Fine-Scale Connectivity Feedback

Official core implementation of **Curvilinear Structure Segmentation with Fine-Scale Connectivity Feedback** (*Signal, Image and Video Processing*, submitted).

**Authors:** Qiang Zhou<sup>1,2</sup>, Yi Feng<sup>2</sup>, Zhiming Chen<sup>2</sup>, Junqing Le<sup>1*</sup>, Xiaofeng Liao<sup>1*</sup>  
<sup>1</sup>College of Computer Science, Chongqing University &nbsp;|&nbsp; <sup>2</sup>SimpleCredit Micro-Lending Company Ltd  
<sup>*</sup>Corresponding authors: `junqingle@cqu.edu.cn`, `xfliao@cqu.edu.cn`

---

## Overview

Segmenting thin curvilinear structures such as pavement cracks, aerial roads, and retinal vessels is challenging because low contrast and background clutter easily induce topological breaks and spurious bridges. Existing shape-adaptive convolutions learn *where* to sample features along tubular trajectories, yet repeated downsampling blurs narrow corridors at the network bottleneck, leaving unresolved *how* neighboring features should interact without bridging across background clutter.

We propose **Fine-Scale Connectivity Feedback (FCF)**, a lightweight bottleneck module that complements adaptive sampling with corridor-verified feature aggregation:
- **Fine-Scale Path Evidence:** Samples shallow $H/4$ features at 9 evenly spaced points along 16 fixed short paths ($r \in \{1, 2\}$ across 8 grid directions) between bottleneck neighbors.
- **Reciprocal Connectivity Aggregation:** Fuses bidirectional corridor scores $(p_{ij}, p_{ji})$ via a stabilized geometric mean $g_{ij} = m_{ij}\sqrt{p_{ij}p_{ji}+\epsilon}$ so context propagation occurs only across mutually verified foreground corridors.
- **Quality-Gated Identity Residual Update:** Applies a single identity-initialized residual update $X' = X + \alpha Q\,\rho([V, C])$ modulated by an occupancy–centerline gate $Q = \beta + (1-\beta)os$.
- **Training-Only Structural Supervision:** All auxiliary heads (corridor, occupancy, centerline, and junction) are supervised solely during training by targets derived automatically from binary masks, keeping inference strictly image-only with zero extra annotations or iterative routing.

In the code, **Ours** (DSCNet + FCF) corresponds to `create_model('dscnet_fc_v2', seed=2027)`.

---

## Architecture

![Architecture of DSCNet + FCF](assets/Fig1.png)

*Overall architecture of Ours (DSCNet + FCF). High-resolution vector PDF: [assets/Fig1.pdf](assets/Fig1.pdf).*

---

## Main Results

All models are trained for 80 epochs from random initialization under a unified recipe and evaluated at native resolution via $512\times512$ sliding windows (stride 384, threshold 0.5).

### 1. Backbone Comparison vs. DSCNet (Three-Run Mean ± SD, 1,476 Held-Out Images)

| Dataset ($N$) | Method | IoU (%) | Dice (%) | clDice (%) | Precision (%) | Recall (%) | Win (%) | Wilcoxon $p_{\text{IoU}}$ / $p_{\text{clDice}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CFD (46) | DSCNet | 57.592 ± 0.798 | 72.743 ± 0.630 | 86.843 ± 0.743 | 65.152 ± 1.337 | 83.954 ± 1.174 | — | — |
| | **Ours** | **58.300** ± 0.302 | **73.314** ± 0.262 | **87.863** ± 0.455 | **65.719** ± 0.261 | **84.579** ± 0.493 | 73.9 | `2.0e-4` / `5.1e-5` |
| Crack500 (1,124) | DSCNet | 55.435 ± 0.709 | 69.736 ± 0.631 | 78.409 ± 0.617 | 67.684 ± 2.641 | **77.212** ± 2.623 | — | — |
| | **Ours** | **55.932** ± 0.449 | **70.123** ± 0.374 | **78.599** ± 0.447 | **68.545** ± 1.356 | 76.813 ± 1.965 | 53.2 | `1.3e-3` / `0.742` |
| DeepCrack (237) | DSCNet | 72.800 ± 1.710 | 83.191 ± 1.387 | 88.951 ± 0.653 | 88.588 ± 1.964 | **81.383** ± 3.294 | — | — |
| | **Ours** | **73.139** ± 1.494 | **83.393** ± 1.156 | **89.292** ± 0.575 | **90.368** ± 0.946 | 80.041 ± 2.129 | 55.7 | `0.263` / `0.011` |
| DRIVE (5-fold, 20) | DSCNet | 66.362 ± 0.192 | 79.596 ± 0.127 | 79.660 ± 0.236 | 80.438 ± 0.195 | 79.626 ± 0.474 | — | — |
| | **Ours** | **66.968** ± 0.172 | **80.052** ± 0.136 | **80.577** ± 0.351 | **80.495** ± 0.479 | **80.560** ± 0.653 | 90.0 | `6.3e-5` / `8.2e-5` |
| MASS Roads (49) | DSCNet | 64.100 ± 0.254 | 77.858 ± 0.183 | 87.476 ± 0.361 | 77.236 ± 1.337 | **78.887** ± 1.606 | — | — |
| | **Ours** | **64.451** ± 0.263 | **78.146** ± 0.204 | **87.732** ± 0.116 | **77.976** ± 1.012 | 78.612 ± 0.859 | 61.2 | `0.064` / `0.318` |
| **Pooled (1,476)** | **13/15 paired run wins** | **+0.474 pp** | — | **+0.252 pp** | — | — | **55.0** | **`2.1e-5` / `0.030`** |

### 2. Architecture Comparison Under the Unified Protocol (IoU %)

| Method | Params (M) | CFD | DeepCrack | Crack500 | MASS Roads | DRIVE | 5-Dataset Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| U-Net / R34 | 24.44 | 50.412 | 67.707 | 50.373 | 61.138 | 58.494 | 57.625 |
| U-Net++ / R34 | 26.08 | 52.207 | 68.489 | 51.513 | 58.459 | 63.060 | 58.746 |
| DeepLabv3+ / R34 (GN) | 22.44 | 49.018 | 67.324 | 52.777 | 60.477 | 56.696 | 57.258 |
| SegFormer-B0 | 3.71 | 50.625 | 71.293 | 54.399 | 60.750 | 59.333 | 59.280 |
| SCSegamba | 3.05 | 47.603 | 69.016 | 54.102 | 61.382 | 60.401 | 58.501 |
| MixerCSeg | 2.51 | 51.354 | 69.468 | 55.316 | 59.065 | 58.066 | 58.654 |
| DCCM-Net | 26.04 | 57.140 | 69.918 | 54.510 | 63.251 | 66.077 | 62.179 |
| DBCNet | 50.57 | 51.662 | **74.486** | 55.336 | 63.225 | 65.716 | 62.085 |
| UltraFastCrackSeg | 0.47 | 54.530 | 72.165 | 55.386 | 61.450 | 59.201 | 60.546 |
| DSCNet | 2.10 | 58.166 | 70.861 | 55.140 | **64.232** | 66.150 | 62.910 |
| **Ours (DSCNet + FCF)** | **2.19** | **58.345** | 71.433 | **55.721** | 64.188 | **66.802** | **63.298** |

### 3. Controlled Component-Removal Ablation (2.19 M Parameters)

| Variant | DeepCrack IoU | DeepCrack Dice | DeepCrack clDice | CFD IoU (3 runs) | CFD Dice (3 runs) | CFD clDice (3 runs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| w/o quality gate | 71.706 | 82.417 | 88.271 | 54.447 ± 0.637 | 69.403 ± 0.511 | 85.258 ± 0.511 |
| w/o reciprocal weighting | 72.772 | 83.203 | 88.963 | 54.598 ± 0.637 | 69.485 ± 0.573 | 84.739 ± 0.960 |
| w/o structural targets | 73.040 | 83.497 | 88.921 | 53.916 ± 0.571 | 68.988 ± 0.423 | 84.514 ± 0.440 |
| w/o path evidence | 73.481 | 83.897 | 89.494 | **55.271** ± 0.557 | **69.989** ± 0.485 | **85.563** ± 0.455 |
| **Ours (full FCF)** | **73.659** | **83.973** | **89.732** | 54.776 ± 0.897 | 69.681 ± 0.812 | 85.463 ± 0.844 |

### 4. Plug-and-Play Generality on ResNet34 U-Net & Unified L4 Efficiency

| Backbone / Dataset | Method | IoU (%) | Dice (%) | clDice (%) | Params (M) | GFLOPs | ms / tile (L4) | FPS | Mem (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CFD (3 runs) | U-Net / R34 | 47.456 ± 2.185 | 61.994 ± 1.747 | 76.184 ± 0.416 | 24.44 | 62.80 | 6.95 | 143.8 | 224.3 |
| | **U-Net / R34 + FCF** | **50.047** ± 0.735 (**+2.59 pp**) | **64.833** ± 1.061 | **79.242** ± 1.599 (**+3.06 pp**) | 24.53 (+0.37%) | 63.70 (+1.43%) | 14.09 | 71.0 | 320.7 |
| DRIVE (5-fold) | U-Net / R34 | 60.389 | 74.735 | 72.943 | — | — | — | — | — |
| | **U-Net / R34 + FCF** | **63.870** (**+3.48 pp**, $p=0.017$) | **77.582** | **76.622** (**+3.68 pp**, $p=0.0012$) | — | — | — | — | — |
| DSCNet Backbone | DSCNet | — | — | — | 2.10 | 80.40 | 64.07 | 15.6 | 797.0 |
| | **Ours (DSCNet + FCF)** | — | — | — | 2.19 (+4.31%) | 81.28 (+1.09%) | 69.97 | 14.3 | 807.0 (+1.25%) |

*Benchmarked on a single NVIDIA L4 GPU at $1 \times 3 \times 512 \times 512$ (FP32, 60 timed passes after 15 warmup iterations).*

---

## Repository Structure

```text
.
├── models.py                         # DSCNet + FCF integration, model factory, and Objective
├── example_smoke_test.py             # Synthetic forward/backward sanity check
├── assets/                           # Paper architecture figure (Fig1.png & vector Fig1.pdf)
├── requirements.txt
├── source_hashes.json                # SHA-256 verification of archived core modules
├── snapshot/backend/cracklab/
│   ├── modules/verified_v3.py        # FCF module (FineVerifiedRouting, fine_curve_v2 mode)
│   ├── modules/verified.py           # Shared boundary-shift utilities
│   ├── modules/common.py             # Shared tensor operations
│   ├── objective_v2.py               # Segmentation + structural supervision loss
│   ├── corridor_targets.py           # Mask-derived corridor, occupancy, centerline, and junction targets
│   ├── losses.py                     # Pixelwise BCE and soft-Dice losses
│   └── metrics.py                    # Thinning utility used in training target construction
└── vendor/dscnet_source/             # DSCNet backbone and upstream MIT license
```

---

## Installation & Quick Start

Requires Python ≥ 3.10. Install PyTorch matching your CUDA/CPU environment from [pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining dependencies and run the smoke test:

```bash
python -m pip install -r requirements.txt
python example_smoke_test.py
```

### Minimal Usage Example

```python
import torch
from models import create_model, Objective

# Instantiate Ours (DSCNet + FCF)
model = create_model('dscnet_fc_v2', seed=2027)
image = torch.randn(1, 3, 64, 64)       # NCHW RGB tensor (H, W divisible by 8)
mask = torch.zeros(1, 1, 64, 64)        # N1HW binary training mask

# Training step (with mask-derived structural supervision)
logits, aux = model(image, return_aux=True)
loss, terms = Objective('dscnet_fc_v2')(logits, aux, mask)
loss.backward()

# Image-only inference (no masks, skeletons, or iterative routing)
model.eval()
with torch.no_grad():
    logits = model(image)
    prediction = (torch.sigmoid(logits) >= 0.5)
```

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{zhou2026fcf,
  author  = {Zhou, Qiang and Feng, Yi and Chen, Zhiming and Le, Junqing and Liao, Xiaofeng},
  title   = {Curvilinear Structure Segmentation with Fine-Scale Connectivity Feedback},
  journal = {Signal, Image and Video Processing},
  year    = {2026},
  note    = {Submitted}
}
```

---

## Acknowledgements & License

The DSCNet backbone is adapted from [YaoleiQi/DSCNet](https://github.com/YaoleiQi/DSCNet) (commit `0e35b2b6ea748a5e8ce7557ea3e580b9951471d6`), included under its MIT License in `vendor/dscnet_source/LICENSE`. Core FCF files retain verified provenance hashes in `source_hashes.json`.
