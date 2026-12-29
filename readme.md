# SPI-Flow: Few-Step Generative Reconstruction for Single-Pixel Imaging via Conditional Rectified Flow

Official PyTorch implementation of **SPI-Flow**, from the paper:

> **SPI-Flow: Few-Step Generative Reconstruction for Single-Pixel Imaging via Conditional Rectified Flow**  
> Ruixin Hu, Ruolan Zhang\*, Zan Jia, Fan Yang, Kun Hong, Zhen Zhang, Zhaoyang Guan  
> *Kunming Institute of Physics, No. 31 Jiaochang East Road, Kunming 650223, Yunnan, China*

- **Code & Sample Results (GitHub)**: [https://github.com/bithrx/spi_reflow](https://github.com/bithrx/spi_reflow.git)
- **Pretrained Weights (Hugging Face)**: [bithrx/spi_reflow_pre-trained_weights](https://huggingface.co/bithrx/spi_reflow_pre-trained_weights/tree/main)

## Overview

Single-pixel imaging (SPI) reconstructs two-dimensional scenes from compressed one-dimensional intensity measurements acquired via spatial light modulation and a single-element detector. At extremely low sampling rates, recovering fine structural contours and high-frequency textures without incurring heavy iterative optimization or multi-hundred-step diffusion overhead remains challenging.

**SPI-Flow** formulates infrared SPI reconstruction as a **measurement-conditioned rectified flow** transport problem:

- **Physics-Derived Back-Projection Conditioning**: Given compressed measurements $\mathbf{y} = \mathbf{M}\mathbf{x} + \boldsymbol{\epsilon}$ with a normalized Rademacher modulation matrix $\mathbf{M} \in \mathbb{R}^{M \times N}$, SPI-Flow computes a parameter-free linear structural proxy $\mathbf{c} = \mathcal{R}(\mathbf{M}^\top \mathbf{y}) \in \mathbb{R}^{1 \times H \times W}$ to condition the velocity field across arbitrary sampling rates ($\text{SR} = M / N$).
- **Few-Step Conditional Rectified Flow**: A straight linear interpolation trajectory $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ connects standard Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ to target images $\mathbf{x}_1$. The network is jointly supervised by a flow matching consistency objective ($\mathcal{L}_{\text{FM}}$) and a $K$-step Euler reconstruction objective ($\mathcal{L}_{\text{rec}}$), enabling accurate inference in **$K = 8$ forward Euler steps** (~0.51 s per $128 \times 128$ image, 14.2–14.7× faster than the 1000-step diffusion baseline HGDM).
- **Spatial-Frequency Parallel Attention U-Net**: A four-stage U-Net backbone ($C = 128$) integrates **Spatial-Frequency Parallel Attention Blocks (SF-Blocks)** at the deepest encoder stage, bottleneck, and first decoder stage. Each SF-Block splits feature channels evenly in parallel between **Local-Window Self-Attention (LWSA)** (alternating regular `W` and shifted `SW` $8 \times 8$ windows) and **Frequency-Domain Global Filtering (FGF)** (2D FFT learnable complex spectral modulation), outperforming serial fusion while reducing parameters and FLOPs.

## Repository Structure

```text
spi_reflow/
├── blocks.py                  # Spatial-frequency parallel attention modules:
│                              # WMSA / WMSA_Block (LWSA), GlobalFilter / GF_block (FGF), CS_Block (SF-Block)
├── model.py                   # Conditional velocity U-Net (EnhancedUNet) and two-stage wrapper (EnhancedUNet_two)
├── dataset.py                 # Rademacher SPI measurement simulation & back-projection datasets (TIVID & MNIST)
├── train.py                   # Training loop, Euler ODE sampling, PSNR validation, and checkpointing
├── test.py                    # Inference & evaluation script (PSNR, SSIM, runtime/FPS, and image export)
├── construction_figures/      
├── GT/                        # 4 sample ground-truth (GT) infrared test images (Scenes 1–4)
├── 1/                         # Reconstructed results of the 4 GT images at 1% sampling rate (M = 164)
├── 4/                         # Reconstructed results of the 4 GT images at 4% sampling rate (M = 656)
├── 10/                        # Reconstructed results of the 4 GT images at 10% sampling rate (M = 1639)
├── requirements.txt           # Python package dependencies
└── README.md                  # Project documentation
```

## Environment Installation

Python 3.9+ and a CUDA-enabled GPU are recommended (all experiments in the paper were conducted on a single NVIDIA GeForce RTX 5080 16 GB GPU with PyTorch).

1. Clone this repository:

```bash
git clone [https://github.com/bithrx/spi_reflow.git](https://github.com/bithrx/spi_reflow.git)
cd spi_reflow
```

2. Install PyTorch matching your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```bash
pip install -r requirements.txt
pip install tqdm matplotlib huggingface_hub
```

> **Note on `timm`**: `blocks.py` imports `DropPath` and `trunc_normal_` from `timm.layers`, which requires `timm >= 0.9.0`.

## Pretrained Checkpoints (Hugging Face)

Pretrained weights on the TIVID infrared dataset ($128 \times 128$, normalized Rademacher measurement matrix with `seed = 42`) are hosted on Hugging Face at **[bithrx/spi_reflow_pre-trained_weights](https://huggingface.co/bithrx/spi_reflow_pre-trained_weights/tree/main)**:

| Sampling Rate (SR) | Measurements (`num_masks`, $M$) | TIVID PSNR (dB) | TIVID SSIM | Checkpoint Filename | File Size | Hugging Face Link |
| :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| **1%** | `164` | **18.97** | **0.515** | `ckpt_best_0.01.pt` | 2.65 GB | [bithrx/spi_reflow_pre-trained_weights](https://huggingface.co/bithrx/spi_reflow_pre-trained_weights/tree/main) |
| **4%** | `656` | 22.02 | 0.651 | `ckpt_best_0.04.pt` | 3.59 GB | [bithrx/spi_reflow_pre-trained_weights](https://huggingface.co/bithrx/spi_reflow_pre-trained_weights/tree/main) |
| **10%** | `1639` | 24.39 | 0.748 | `ckpt_best_0.10.pt` | 3.59 GB | [bithrx/spi_reflow_pre-trained_weights](https://huggingface.co/bithrx/spi_reflow_pre-trained_weights/tree/main) |

### Downloading Checkpoints

You can download individual `.pt` files directly from the Hugging Face webpage above, or pull them into `./checkpoints` via `huggingface-cli`:

```bash
mkdir -p checkpoints

# Download all three checkpoints (9.84 GB total)
huggingface-cli download bithrx/spi_reflow_pre-trained_weights --local-dir ./checkpoints

# Or download a single sampling-rate checkpoint (e.g., 1% SR)
huggingface-cli download bithrx/spi_reflow_pre-trained_weights ckpt_best_0.01.pt --local-dir ./checkpoints
```

Alternatively, using `git-lfs`:

```bash
git lfs install
git clone [https://huggingface.co/bithrx/spi_reflow_pre-trained_weights](https://huggingface.co/bithrx/spi_reflow_pre-trained_weights) checkpoints
```

> **Important**: When evaluating a checkpoint in `test.py`, make sure `num_masks` matches the checkpoint's sampling rate (`164` for `ckpt_best_0.01.pt`, `656` for `ckpt_best_0.04.pt`, or `1639` for `ckpt_best_0.10.pt`) and keep `seed = 42` so the generated Rademacher measurement matrix aligns with training.

## Quick Demo & Evaluation (`test.py`)

You can verify reconstruction quality immediately without downloading the full TIVID dataset by running `test.py` on the 4 sample ground-truth images included in this repository (or on the full 520-image TIVID test set).

### 1. Configure `test.py`

Open `test.py` and update the directory/checkpoint paths (replacing the local Windows paths) along with `num_masks` and `flow_steps`:

```python
test_img_path    = "./construction_figures"               # Folder of GT test images (*.png, *.jpg, *.jpeg)
checkpoint_path  = "./checkpoints/ckpt_best_0.01.pt"      # ckpt_best_0.01.pt | ckpt_best_0.04.pt | ckpt_best_0.10.pt
save_results_dir = "./results_1pct"                       # Output directory for reconstructed images

num_masks  = 164   # Must match checkpoint: 164 (1% SR), 656 (4% SR), or 1639 (10% SR)
flow_steps = 8     # Paper setting: 8 Euler steps (~0.50 s/img; code default is 50)
```

> **Automatic Model Detection**: `load_model()` in `test.py` inspects the `is_two_model` and `stage` fields stored in each `.pt` file to automatically instantiate either `EnhancedUNet` (`ckpt_best_0.01.pt`) or `EnhancedUNet_two` (`ckpt_best_0.04.pt`, `ckpt_best_0.10.pt`).

### 2. Run Inference

```bash
python test.py
```

### 3. Outputs

For each test image, `test.py` simulates the normalized Rademacher measurement and linear back-projection $\mathbf{c} = \mathcal{R}(\mathbf{M}^\top \mathbf{y})$, integrates the conditional velocity field via forward Euler steps, computes PSNR, SSIM, and per-image latency, and exports the reconstructed grayscale image as:

```text
{img_name}_PSNR_{psnr:.2f}_SSIM_{ssim:.4f}_Time_{infer_time_ms:.2f}ms.png
```

After processing all images, `test.py` prints a summary report containing the mean ± std of PSNR (dB), SSIM, per-image inference latency (ms/img), total runtime, and FPS.

## Dataset Preparation (Full TIVID Training & Testing)

### TIVID Infrared Dataset

Experiments in the paper use the **TIVID** infrared dataset resized and center-cropped to $128 \times 128$ ($N = 16,384$ pixels) and normalized to $[-1, 1]$:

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
    │   ├── 0002.png
    │   └── ...
    ├── test_002/
    └── ...
```

*(Optional)* `dataset.py` also includes `MnistTrainDataset` and `MnistTestDataset` readers for quick debugging on IDX3-ubyte MNIST files.

## Training (`train.py`)

### 1. Set Paths and Sampling Rate

Fill in the directory paths at the top of `train.py`:

```python
train_img_path = "./data/train_PNG"
test_img_path  = "./data/test_PNG"
save_dir       = "./checkpoints/sr_0.01"
```

For $128 \times 128$ images ($N = 16,384$), set `num_masks` ($M = \lceil \text{SR} \cdot N \rceil$) in **`dataset.py` (line 13)** (and keep `train.py` line 32 consistent) according to the target sampling rate:

| Sampling Rate (SR) | Measurements (`num_masks`, $M$) | Image Resolution | Random Seed |
| :---: | :---: | :---: | :---: |
| **1%** | `164` | `128 x 128` | `42` |
| **4%** | `656` | `128 x 128` | `42` |
| **10%** | `1639` | `128 x 128` | `42` |

### 2. Hyperparameter Settings

To reproduce the single-stage **SPI-Flow** configuration reported in Section 3.1 of the paper (or run the two-stage uncertainty-weighted training in `train.py`), verify the following hyperparameters:

| Parameter in `train.py` | Paper Setting (Sec. 3.1) | Code Default | Description |
| :--- | :---: | :---: | :--- |
| `batch_size` | `4` | `8` | Training mini-batch size |
| `lr` | `1e-4` | `1e-4` | Initial Adam learning rate (`StepLR`, `step_size=200`, `gamma=0.8`) |
| `num_epochs` | `200` | `800` | Total training epochs |
| `recon_steps` | `8` | `8` | Euler steps $K$ for reconstruction loss $\mathcal{L}_{\text{rec}}$ (gradients retained on final step) |
| `flow_steps` | `8` | `50` | Euler steps $K$ for validation ODE sampling |
| `lambda_rec` | `10.0` | `10.0` | Weight $\lambda_{\text{rec}}$ in $\mathcal{L} = \mathcal{L}_{\text{FM}} + \lambda_{\text{rec}}\mathcal{L}_{\text{rec}}$ |
| `base_ch` | `128` | `128` | Base channel width $C$ of the four-stage U-Net |
| `window_size` / `head_dim` | `8` / `32` | `8` / `32` | LWSA local window size and attention head dimension |
| `use_uncertainty` | `False` | `True` | `False`: standard single-stage SPI-Flow; `True`: two-stage uncertainty-weighted training (switches to `EnhancedUNet_two` at `stage_switch_epoch = 200`) |

### 3. Run Training

```bash
python train.py
```

During training, `train.py` evaluates validation PSNR, saves side-by-side `[Ground Truth | Reconstruction]` sample grids (`sample_epoch_XXX.png`), updates `ckpt_last.pt` and `ckpt_best.pt`, and automatically resumes if `ckpt_last.pt` exists in `save_dir`.

## Main Results

### Quantitative Performance & Complexity on TIVID

Performance and computational complexity of **SPI-Flow** ($128 \times 128$, $K = 8$ Euler steps) on the TIVID test set (520 frames across 52 scenes):

| Sampling Rate | Measurements ($M$) | PSNR (dB) | SSIM | Inference Time (s) | Params (M) | MACs (G) | FLOPs (G) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1%** | 164 | **18.97** | **0.515** | 0.493 | 234.99 | 1,977.02 | 3,963.52 |
| **4%** | 656 | 22.02 | 0.651 | 0.502 | 234.99 | 1,977.03 | 3,963.54 |
| **10%** | 1639 | 24.39 | 0.748 | 0.514 | 234.99 | 1,977.04 | 3,963.57 |

At the extreme **1% sampling rate**, SPI-Flow achieves the best PSNR (**18.97 dB**) and SSIM (**0.515**) among all 16 compared baselines—outperforming CS-Net (18.76 dB / 0.481), TransCS (18.39 dB / 0.467), HATNet (18.07 dB / 0.455), ReconNet (18.38 dB / 0.447), and HGDM (17.71 dB / 0.410), while reducing MACs/FLOPs by **93.6%** and running **14.2–14.7× faster** than HGDM (~7.24 s).

## Citation

If you find this repository or pretrained weights useful in your research, please consider citing our work:

```bibtex
@article{hu2026spiflow,
  title   = {SPI-Flow: Few-Step Generative Reconstruction for Single-Pixel Imaging via Conditional Rectified Flow},
  author  = {Hu, Ruixin and Zhang, Ruolan and Jia, Zan and Yang, Fan and Hong, Kun and Zhang, Zhen and Guan, Zhaoyang},
  journal = {Optics \& Laser Technology},
  year    = {2026}
}
```

## Contact

For questions regarding the paper, code, or pretrained models, please open a GitHub issue or contact the corresponding author: **Ruolan Zhang** (`zrl_david@qq.com`).
