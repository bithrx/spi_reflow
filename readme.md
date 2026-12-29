# SPI-Flow: Few-Step Generative Reconstruction for Single-Pixel Imaging via Conditional Rectified Flow

Official PyTorch implementation of **SPI-Flow**, from the paper:

> **SPI-Flow: Few-Step Generative Reconstruction for Single-Pixel Imaging via Conditional Rectified Flow**  
> Ruixin Hu, Ruolan Zhang\*, Zan Jia, Fan Yang, Kun Hong, Zhen Zhang, Zhaoyang Guan  
> *Kunming Institute of Physics, Kunming 650223, Yunnan, China*

## Overview

Single-pixel imaging (SPI) reconstructs two-dimensional scenes from compressed one-dimensional intensity measurements acquired via spatial light modulation and a single-element detector. At extremely low sampling rates, recovering fine structural contours and high-frequency textures without incurring heavy iterative or multi-hundred-step diffusion overhead remains challenging.

**SPI-Flow** formulates infrared SPI reconstruction as a **measurement-conditioned rectified flow** transport problem:

- **Physics-Derived Back-Projection Conditioning**: Given compressed measurements $\mathbf{y} = \mathbf{M}\mathbf{x} + \boldsymbol{\epsilon}$ with a normalized Rademacher modulation matrix $\mathbf{M} \in \mathbb{R}^{M \times N}$, SPI-Flow computes a parameter-free linear structural proxy $\mathbf{c} = \mathcal{R}(\mathbf{M}^\top \mathbf{y}) \in \mathbb{R}^{1 \times H \times W}$ to condition the velocity field across arbitrary sampling rates ($\text{SR} = M / N$).
- **Few-Step Conditional Rectified Flow**: A straight linear interpolation trajectory $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ connects standard Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ to target images $\mathbf{x}_1$. The network is jointly supervised by a flow matching consistency objective ($\mathcal{L}_{\text{FM}}$) and a $K$-step Euler reconstruction objective ($\mathcal{L}_{\text{rec}}$), enabling accurate inference in **$K = 8$ forward Euler steps** (~0.51 s per $128 \times 128$ image, 14.2–14.7× faster than the 1000-step diffusion baseline HGDM).
- **Spatial-Frequency Parallel Attention U-Net**: A four-stage U-Net backbone ($C = 128$) integrates **Spatial-Frequency Parallel Attention Blocks (SF-Blocks)** at the deepest encoder stage, bottleneck, and first decoder stage. Each SF-Block splits channels in parallel between **Local-Window Self-Attention (LWSA)** (alternating regular `W` and shifted `SW` $8 \times 8$ windows) and **Frequency-Domain Global Filtering (FGF)** (2D FFT learnable complex spectral modulation).

## Repository Structure

```text
spi_reflow/
├── blocks.py          # Spatial-frequency parallel attention modules:
│                      # WMSA / WMSA_Block (LWSA), GlobalFilter / GF_block (FGF), CS_Block (SF-Block)
├── model.py           # Conditional velocity U-Net (EnhancedUNet) and two-stage wrapper (EnhancedUNet_two)
├── dataset.py         # Rademacher SPI measurement simulation & back-projection datasets
├── train.py           # Training loop, Euler ODE sampling, PSNR evaluation, and checkpointing
├── requirements.txt   # Python package dependencies
└── README.md          # Documentation
```

## Environment Installation

Python 3.9+ and a CUDA-enabled GPU are recommended (experiments in the paper were conducted on a single NVIDIA GeForce RTX 5080 16 GB GPU with PyTorch).

1. Clone this repository:

```bash
git clone https://github.com/bithrx/spi_reflow.git
cd spi_reflow
```

2. Install PyTorch matching your CUDA driver from [pytorch.org](https://xrtxe.com/gemini/official/search?q=https%3A%2F%2Fpytorch.org%2Fget-started%2Flocally%2F), then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

> **Note on `timm`**: `blocks.py` imports `DropPath` and `trunc_normal_` from `timm.layers`, which requires `timm >= 0.9.0`.

## Dataset Preparation

### TIVID Infrared Dataset

Experiments in the paper use the **TIVID** infrared dataset resized to $128 \times 128$ ($N = 16,384$ pixels) and normalized to $[-1, 1]$:

- **Training set**: 466 scene subdirectories (`train_*`), randomly sampling 22 PNG frames per scene with `seed = 42` (10,252 frames in total).
- **Test set**: 52 scene subdirectories (`test_*`), randomly sampling 10 PNG frames per scene with `seed = 42` (520 frames in total).

Organize the dataset folders as follows:

```text
data/
├── train_PNG/
│   ├── train_001/
│   │   ├── 0001.png
│   │   ├── 0002.png
│   │   └── ...
│   ├── train_002/
│   └── ...
└── test_PNG/
    ├── test_001/
    │   ├── 0001.png
    │   └── ...
    ├── test_002/
    └── ...
```

*(Optional)* `dataset.py` also includes `MnistTrainDataset` and `MnistTestDataset` utilities for quick debugging on IDX3-ubyte MNIST files.

## Configuration and Training

### 1. Set Paths and Sampling Rate

Before starting training, update the directory paths at the top of `train.py`:

```python
train_img_path = "./data/train_PNG"
test_img_path  = "./data/test_PNG"
save_dir       = "./checkpoints"
```

For $128 \times 128$ images ($N = 16,384$), set the measurement count `num_masks` ($M = \lceil \text{SR} \cdot N \rceil$) in **both `dataset.py` and `train.py`** according to the target sampling rate:

| Sampling Rate (SR) | Measurements (`num_masks`, $M$) | Image Resolution | Random Seed |
| :--- | :---: | :---: | :---: |
| **1%** | `164` | `128 x 128` | `42` |
| **4%** | `656` | `128 x 128` | `42` |
| **10%** | `1639` | `128 x 128` | `42` |

### 2. Hyperparameter Settings

To reproduce the standard single-stage **SPI-Flow** configuration reported in Section 3.1 of the paper, configure the hyperparameters in `train.py` as follows:

| Parameter in `train.py` | Paper Setting (Sec. 3.1) | Code Default | Description |
| :--- | :---: | :---: | :--- |
| `batch_size` | `4` | `8` | Training mini-batch size |
| `lr` | `1e-4` | `1e-4` | Initial Adam learning rate |
| `num_epochs` | `200` | `800` | Total training epochs |
| `recon_steps` | `8` | `8` | Euler steps $K$ for reconstruction loss $\mathcal{L}_{\text{rec}}$ |
| `flow_steps` | `8` | `50` | Euler steps $K$ for validation/inference ODE sampling |
| `lambda_rec` | `10.0` | `10.0` | Weight $\lambda_{\text{rec}}$ balancing $\mathcal{L}_{\text{FM}} + \lambda_{\text{rec}}\mathcal{L}_{\text{rec}}$ |
| `base_ch` | `128` | `128` | Base channel width $C$ of U-Net |
| `window_size` / `head_dim` | `8` / `32` | `8` / `32` | LWSA local window size and attention head dimension |
| `use_uncertainty` | `False` | `True` | Set `False` for standard single-stage SPI-Flow; `True` enables experimental two-stage uncertainty weighting |

### 3. Run Training

Start training with:

```bash
python train.py
```

During training, `train.py` automatically:
- Evaluates reconstruction PSNR and exports side-by-side `[Ground Truth | Reconstruction]` sample grids (`sample_epoch_XXX.png`) to `save_dir`.
- Saves the latest checkpoint (`ckpt_last.pt`) and highest-PSNR checkpoint (`ckpt_best.pt`), and automatically resumes from `ckpt_last.pt` if present in `save_dir`.

### 4. Few-Step Inference Example

To reconstruct images from back-projected measurements using a trained checkpoint in Python:

```python
import torch
from model import EnhancedUNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EnhancedUNet(
    in_ch=2, out_ch=1, base_ch=128, time_emb_dim=512,
    num_res_blocks=2, use_cs_block=True, head_dim=32, window_size=8
).to(device)

ckpt = torch.load("./checkpoints/ckpt_best.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"], strict=False)
model.eval()

# c: back-projected condition R(M^T y) with shape [B, 1, 128, 128]
K = 8
dt = 1.0 / K
with torch.no_grad():
    x = torch.randn_like(c)
    for k in range(K):
        t = torch.full((c.size(0),), k / K, device=device, dtype=torch.float32)
        out = model(torch.cat([x, c], dim=1), t)
        v = out[0] if isinstance(out, (list, tuple)) else out
        x = x + v * dt
    x_recon = x.clamp(-1.0, 1.0)
```

## Main Results on TIVID

Quantitative performance and computational complexity of **SPI-Flow** ($128 \times 128$, $K = 8$ Euler steps) on the TIVID test set (520 frames across 52 scenes):

| Sampling Rate | Measurements ($M$) | PSNR (dB) | SSIM | Inference Time (s) | Params (M) | MACs (G) | FLOPs (G) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1%** | 164 | **18.97** | **0.515** | 0.493 | 234.99 | 1,977.02 | 3,963.52 |
| **4%** | 656 | 22.02 | 0.651 | 0.502 | 234.99 | 1,977.03 | 3,963.54 |
| **10%** | 1639 | 24.39 | 0.748 | 0.514 | 234.99 | 1,977.04 | 3,963.57 |

### Real-World SWIR SPI Adaptation

In physical short-wave infrared (SWIR, 1050 nm) single-pixel imaging experiments (DMD operating at 100 Hz with $6 \times 6$ macropixel binning over $768 \times 768$ micromirrors and complementary Rademacher modulation), the TIVID-pretrained model is fine-tuned for 100 epochs (`batch_size = 4`, `lr = 5e-5`, `StepLR(step_size=50, gamma=0.5)`) with the encoder frozen and mid-level/decoder blocks trainable.

## Citation

If you find this repository useful for your research, please consider citing our work:

```bibtex
@article{hu2026spiflow,
  title   = {SPI-Flow: Few-Step Generative Reconstruction for Single-Pixel Imaging via Conditional Rectified Flow},
  author  = {Hu, Ruixin and Zhang, Ruolan and Jia, Zan and Yang, Fan and Hong, Kun and Zhang, Zhen and Guan, Zhaoyang},
  journal = {Optics \& Laser Technology},
  year    = {2026}
}
```

## Contact

For questions regarding the paper or code, please open a GitHub issue or contact the corresponding author: **Ruolan Zhang** (`zrl_david@qq.com`).
