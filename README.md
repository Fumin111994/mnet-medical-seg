# M-Net: Math-Augmented Network for Medical Image Segmentation

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Official implementation of **"M-Net: Integrating Spectral Features and Physical Field Operators into Deep Learning for Medical Image Segmentation"**.

## Overview

M-Net enhances the U-Net architecture by integrating three complementary mathematical priors:

1. **Spectral Feature Extraction (SFE)** -- Log condition number computed from *centered* local 3x3 pixel matrices via batched SVD, providing a continuous measure of texture ill-conditioning.
2. **Physical Field Operator (PFO)** -- Divergence (Laplacian) and a *discrete curl-like boundary irregularity operator* derived from image gradient fields.
3. **Math-Attention Gate (MAG)** -- Attention mechanism at skip connections that uses mathematical features to generate spatial weight masks, preventing dilution of mathematical priors in deep layers.

## Key Results

| Dataset | Task | U-Net DSC | M-Net DSC | Improvement |
|---------|------|-----------|-----------|-------------|
| LiTS | Liver Segmentation | 66.05% | **78.42%** | +12.37% |
| KiTS | Kidney Segmentation | 72.63% | **76.15%** | +3.52% |
| BraTS | Brain Tumor Segmentation | 78.12% | **83.67%** | +5.55% |

> **Note on LiTS absolute DSC**: The 2D slice-based evaluation (without 3D context or post-processing) yields lower absolute values than 3D methods. The *relative* improvement over the identically configured U-Net baseline (+12.37%) demonstrates the effectiveness of mathematical priors.

## Architecture

![M-Net Architecture](docs/architecture.png)

## Repository Structure

```
mnet/
├── mnet/
│   ├── models/
│   │   ├── unet.py              # U-Net backbone
│   │   └── math_modules.py      # SFE, PFO, MAG, M-Net
│   ├── data/
│   │   └── dataset.py           # Data loader for medical images
│   └── utils/
│       ├── loss.py              # Dice, Weighted BCE, Combined loss
│       └── metrics.py           # DSC, IoU, HD95, Sensitivity, Specificity
├── configs/
│   └── lits_baseline.yaml       # Example configuration
├── train.py                      # Training script
├── evaluate.py                   # Evaluation script
├── requirements.txt
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourname/mnet-medical-seg.git
cd mnet-medical-seg

# Create conda environment
conda create -n mnet python=3.10
conda activate mnet

# Install dependencies
pip install -r requirements.txt
```

## Data Preparation

Organize your dataset as follows:

```
data/LiTS/
  train/
    images/     # Training CT slices (.png)
    masks/      # Binary liver masks (.png)
  val/
    images/     # Validation CT slices (.png)
    masks/      # Binary liver masks (.png)
  test/
    images/     # Test CT slices (.png)
    masks/      # Binary liver masks (.png)
```

## Training

### Train Full M-Net (with MAG)

```bash
python train.py \
  --config configs/lits_baseline.yaml \
  --variant mag \
  --seed 42
```

### Ablation Studies

```bash
# M-Net without MAG (simple concatenation)
python train.py --config configs/lits_baseline.yaml --variant concat --seed 42

# Baseline U-Net
python train.py --config configs/lits_baseline.yaml --variant unet --seed 42
```

### Multi-seed Training (for statistical robustness)

```bash
for seed in 42 123 456; do
  python train.py --config configs/lits_baseline.yaml --variant mag --seed $seed
done
```

## Evaluation

```bash
python evaluate.py \
  --config configs/lits_baseline.yaml \
  --checkpoint checkpoints/mnet_lits_mag_seed42/best_model.pth \
  --test_dir data/LiTS/test \
  --output_dir results/predictions \
  --save_predictions
```

## Key Implementation Details

### Centered Local Pixel Matrix (Definition 3.1)

```python
# Mean centering is essential!
mu = M.mean(dim=(1, 2), keepdim=True)
M_bar = M - mu  # centered matrix
```

Without mean centering, homogeneous regions yield rank-1 constant matrices with condition number -> infinity. Mean centering ensures kappa ~ 0 in smooth regions and kappa >> 1 at boundaries.

### Discrete Curl-like Operator (Definition 3.4, Remark 3.2)

This is **not** the continuous curl of a gradient field (which is identically zero). It is a discrete curl-like descriptor that captures mixed-derivative inconsistency:

```python
g_x = Sobel_x * I    # horizontal gradient
g_y = Sobel_y * I    # vertical gradient
dg_y_dx = g_y conv [-1, 0, 1]   # horizontal difference
dg_x_dy = g_x conv [-1; 0; 1]   # vertical difference
curl = |dg_y_dx - dg_x_dy|
```

The two 1D difference kernels are distinct, ensuring the operator is not identically zero.

## Citation

```bibtex
@article{zhu2025mnet,
  title={M-Net: Integrating Spectral Features and Physical Field Operators into Deep Learning for Medical Image Segmentation},
  author={Zhu, Jing and Wang, Ye and Wang, Fumin},
  journal={arXiv preprint},
  year={2025},
  institution={Xi'an Jiaotong University, School of Physics}
}
```

## License

This project is licensed under the MIT License.

## Contact

For questions or issues, please contact Fumin Wang (fwang1991@xjtu.edu.cn).
