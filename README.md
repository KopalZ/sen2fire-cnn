# Multispectral Wildfire Detection with a 2D U-Net

Pixel-level wildfire segmentation on the [Sen2Fire](https://doi.org/10.5281/zenodo.10881058) benchmark using 12-band Sentinel-2 imagery and a PyTorch U-Net.

The project compares a weighted cross-entropy baseline with an augmented U-Net trained with a combined weighted cross-entropy + Dice objective. All metrics below come from the recorded Kaggle run stored in [`notebooks/03_end_to_end_kaggle_experiment.ipynb`](notebooks/03_end_to_end_kaggle_experiment.ipynb).

| Test-set metric (fire class) | Baseline U-Net | Improved U-Net |
| :--- | ---: | ---: |
| Fire IoU | 0.0332 | **0.1704** |
| Fire F1 | 0.0644 | **0.2912** |
| Fire precision | 0.2934 | **0.4285** |
| Fire recall | 0.0361 | **0.2206** |

---

## 1. Project Overview

Wildfires are small, spatially sparse events inside very large landscapes. A pixel-level detector must separate active fire from vegetation, soil, water, smoke, and clouds while operating under extreme class imbalance. Sentinel-2's 12 spectral bands — including red-edge, near-infrared (NIR), and short-wave infrared (SWIR) — provide signal that is not visible in plain RGB imagery.

This repository implements and evaluates a semantic segmentation pipeline that:

- reads 512 × 512 × 12 Sentinel-2 L2A patches directly from the official `Sen2Fire.zip` archive (no full extraction required);
- converts digital numbers to BOA reflectance and trains a 2D U-Net to predict `{0: background, 1: fire}` masks;
- evaluates with pixel-level fire precision, recall, F1, IoU, background IoU, and mIoU instead of overall accuracy, which is dominated by background pixels;
- benchmarks a baseline against an augmented, Dice-assisted variant on a held-out scene.

The task is practically relevant to burned-area mapping and early wildfire monitoring, where recall on the fire class matters more than raw pixel accuracy.

---

## 2. Dataset & Preprocessing

### Source

| Item | Value |
| :--- | :--- |
| Dataset | Sen2Fire — *A Challenging Benchmark Dataset for Wildfire Detection using Sentinel Data* |
| Repository | Zenodo record `10881058` |
| DOI | `10.5281/zenodo.10881058` |
| Archive | `Sen2Fire.zip` — 6,346,737,700 bytes (~5.91 GiB) |
| MD5 | `135be2af2a8577c6deb12cbd7cc76c1a` |
| License | Not listed in the Zenodo metadata at audit time |

> The raw dataset is **not** committed to this repository. See [How to Reproduce](#6-how-to-reproduce) for the download and checksum commands.

### Structure and splits

The archive contains 2,466 `.npz` patches, each with a 12-channel image and a binary mask:

| Scene | Patches | Official split |
| :--- | ---: | :--- |
| `scene1` | 864 | train |
| `scene2` | 594 | train |
| `scene3` | 504 | validation |
| `scene4` | 504 | test |
| **Total** | **2,466** | **1,458 / 504 / 504** |

Splits are **scene-based**, not random patch-based, which prevents spatial leakage between training and evaluation. The manifests are committed under [`data/splits/`](data/splits) and their line counts were verified against the archive contents.

### Preprocessing actually applied

- Image tensors: `(12, 512, 512)`, `float32`, integer DN divided by `10000.0` to physical BOA reflectance in approximately `[0, 1]`.
- Labels: `(512, 512)`, `int64`, verified to contain only `{0, 1}` values.
- No resizing, cropping, per-channel standardization, or synthetic cleaning was applied.
- **Baseline:** no augmentation.
- **Improved:** online random horizontal flip (`p=0.5`), random vertical flip (`p=0.5`), and random 90° rotation (`k ∈ {0, 1, 2, 3}`), applied identically to image and mask.

The project audit reports approximately **3.39% fire pixels** across the dataset, confirming extreme class imbalance. That figure is documented in [`docs/NOTEBOOK_READINESS_AUDIT.md`](docs/NOTEBOOK_READINESS_AUDIT.md); the raw per-patch audit output was not preserved in this repository.

Example patches and all 12 channels are shown in [`docs/figures/dataset_samples_rgb_falsecolor_gt.png`](docs/figures/dataset_samples_rgb_falsecolor_gt.png) and [`docs/figures/dataset_12_channels.png`](docs/figures/dataset_12_channels.png).

---

## 3. Model Architecture & Training Setup

### Architecture

A classic 2D U-Net implemented in PyTorch:

- Encoder: 4 down blocks (`MaxPool2d` + double `3×3 Conv → BatchNorm → ReLU`).
- Decoder: 4 up blocks with bilinear upsampling, skip concatenation, and double convolutions.
- Input: 12 channels; output: 2 logits at full `512 × 512` resolution.
- Base width: 64 filters; `bilinear=True`.
- Parameters: **17,268,226** (trainable), verified with `sum(p.numel() for p in model.parameters())`.

Source: [`src/models/unet.py`](src/models/unet.py).

![Training pipeline overview](docs/figures/training_pipeline_diagram.png)

### Training configuration

Both runs used the same architecture and data pipeline, and were executed on Kaggle with **2 × NVIDIA Tesla T4** GPUs using `DataParallel`, mixed precision (`autocast` FP16 + `GradScaler`), and batch size 8. The best checkpoint was selected by **validation fire IoU**.

| Setting | Baseline U-Net | Improved U-Net |
| :--- | :--- | :--- |
| Epochs | 5 | 12 |
| Optimizer | Adam | Adam |
| Learning rate | `1e-3` | `3e-4` |
| Weight decay | `1e-4` | `1e-4` |
| Batch size | 8 | 8 |
| Loss | Weighted CE, class weights `[1.0, 10.0]` | `0.5 ×` weighted CE `+ 0.5 ×` soft Dice |
| Augmentation | None | Horizontal/vertical flips + 90° rotations |
| Seed | Not recorded | `torch.manual_seed(42)` |
| Training time (recorded) | 8.73 min | 38.58 min |

> [`configs/baseline.yaml`](configs/baseline.yaml) is the planned 30-epoch configuration template. The empirical runs above used 5 and 12 epochs hard-coded in the experiment notebook.

### Environment recorded in the Kaggle run

| Component | Version / hardware |
| :--- | :--- |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| NumPy | 2.1.3 |
| Matplotlib | 3.10.0 |
| PyYAML | 6.0.3 |
| GPU | 2 × Tesla T4 |

Local development machine (used only for code inspection and CPU smoke tests) has no CUDA GPU; see [`docs/ENVIRONMENT_AUDIT.md`](docs/ENVIRONMENT_AUDIT.md).

---

## 4. Evaluation Results & Benchmarking

Metrics are pixel-level, computed on the 504-patch test scene (`scene4`) using `argmax` at threshold 0.5. No threshold tuning, test-time augmentation, or post-processing was applied.

### Test set

| Metric | Baseline U-Net | Improved U-Net |
| :--- | ---: | ---: |
| Accuracy | 0.9393 | 0.9380 |
| Fire precision | 0.2934 | **0.4285** |
| Fire recall | 0.0361 | **0.2206** |
| Fire F1 | 0.0644 | **0.2912** |
| Fire IoU | 0.0332 | **0.1704** |
| Background IoU | 0.9392 | 0.9372 |
| mIoU | 0.4862 | **0.5538** |

The improved model trades a negligible amount of overall accuracy (0.9393 → 0.9380) for an approximate **5.1× increase in fire IoU** and **6.1× increase in fire recall**. Accuracy remains nearly constant because background pixels dominate the test set; fire IoU and fire F1 are the meaningful comparison.

### Best validation checkpoint

| Run | Best epoch | Val loss | Fire precision | Fire recall | Fire F1 | Fire IoU | mIoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 4 / 5 | 0.4849 | 0.1512 | 0.1150 | 0.1306 | 0.0699 | 0.5076 |
| Improved | 4 / 12 | 0.6332 | 0.4291 | 0.3959 | 0.4118 | 0.2593 | 0.6093 |

![Baseline vs improved test metrics](docs/figures/baseline_vs_improved_test_metrics.png)

![Validation curves of the improved model](docs/figures/improved_training_curves.png)

### Qualitative analysis

- The best individual test patch (sample 324) reached a **Fire IoU of 0.7182**.
- The same model predicted **0 fire pixels** on sample 21, which contains 3,344 ground-truth fire pixels. This illustrates that aggregate scores still hide complete misses on some patches.

![Best-case overlay for sample 324](docs/figures/improved_sample_324_overlay.png)

Additional figures:

- Baseline training curves — [`docs/figures/baseline_training_curves.png`](docs/figures/baseline_training_curves.png)
- Baseline test prediction — [`docs/figures/baseline_test_prediction.png`](docs/figures/baseline_test_prediction.png)
- Improved prediction (sample 21, missed fire) — [`docs/figures/improved_prediction_visualization.png`](docs/figures/improved_prediction_visualization.png)
- Best prediction (sample 324) — [`docs/figures/improved_best_prediction_sample.png`](docs/figures/improved_best_prediction_sample.png)

> Inference latency, throughput, FLOPs, and memory usage were **not recorded**. Only parameter count is available.

---

## 5. Repository Structure

```text
sen2fire-cnn/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── baseline.yaml                 # Planned baseline hyperparameters and paths
├── data/
│   ├── README.md                     # Dataset download and storage policy
│   ├── raw/                          # Raw Sen2Fire.zip (git-ignored)
│   ├── processed/                    # Optional preprocessed arrays (git-ignored)
│   └── splits/                       # Official scene-based train/val/test manifests
├── docs/
│   ├── ENVIRONMENT_AUDIT.md          # Local hardware/software audit
│   ├── NOTEBOOK_READINESS_AUDIT.md   # Notebook static/execution audit
│   └── figures/                      # Result figures and pipeline diagram
├── notebooks/
│   ├── 01_dataset_exploration.ipynb  # Dataset metadata, download, and label audit
│   ├── 02_baseline_training.ipynb    # One-batch pipeline dry run (CPU-friendly)
│   └── 03_end_to_end_kaggle_experiment.ipynb  # Full recorded Kaggle run, outputs intact
├── src/
│   ├── data/dataset.py               # Zip-aware PyTorch Dataset
│   ├── models/unet.py                # 2D U-Net
│   ├── training/losses.py            # Weighted cross-entropy
│   └── evaluation/metrics.py         # Confusion matrix and fire metrics
├── tests/
│   ├── test_baseline_pipeline.py     # Full pipeline tests on synthetic 512×512 patches
│   └── test_smoke.py                 # Fast CPU smoke tests (64×64)
├── reports/figures/                  # Output directory for regenerated figures
└── checkpoints/                      # Model checkpoints (git-ignored)
```

> `notebooks/03_end_to_end_kaggle_experiment.ipynb` is preserved as an **empirical record** with its original outputs. It contains Kaggle-specific absolute paths and hard-coded `DataParallel(device_ids=[0, 1])`, plus a few broken diagnostic cells documented in the audit. It is not a runnable end-to-end pipeline without modification.

---

## 6. How to Reproduce

### 6.1 Clone and install

```bash
git clone https://github.com/KopalZ/sen2fire-cnn.git
cd sen2fire-cnn

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

For a CUDA build of PyTorch, install it from the official index matching your driver, for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 6.2 Download the dataset

```bash
mkdir -p data/raw
curl -L -o data/raw/Sen2Fire.zip \
  "https://zenodo.org/api/records/10881058/files/Sen2Fire.zip/content"
```

Verify the checksum:

```bash
python -c "import hashlib; p='data/raw/Sen2Fire.zip'; h=hashlib.md5(); [h.update(c) for c in iter(lambda: open(p,'rb').read(8*1024*1024), b'')]; print(h.hexdigest())"
```

Expected MD5: `135be2af2a8577c6deb12cbd7cc76c1a`.

The dataset loader can read the ZIP directly; extraction is not required.

### 6.3 Run the notebooks

Notebook execution needs JupyterLab, which is not a runtime library dependency of the project:

```bash
pip install jupyterlab
jupyter lab
```

1. `notebooks/01_dataset_exploration.ipynb` — verifies Zenodo metadata, archive integrity, patch counts, and label distribution.
2. `notebooks/02_baseline_training.ipynb` — validates the data pipeline with a one-batch forward/backward pass. On a CPU-only machine it automatically creates temporary synthetic patches, so it runs without the 5.91 GiB archive.
3. `notebooks/03_end_to_end_kaggle_experiment.ipynb` — the recorded full experiment (5-epoch baseline and 12-epoch improved run). To rerun it, update the `/kaggle/...` paths and replace the hard-coded `device_ids=[0, 1]` with a dynamic device list. See the audit notes.

### 6.4 Run the tests

```bash
python -m unittest tests.test_smoke -v
python -m unittest tests.test_baseline_pipeline -v   # slower: 512×512 synthetic patches
```

The smoke suite validates preprocessing, tensor shapes, loss finiteness, and metric ranges on CPU in under a second.

> There is currently no standalone `train.py` / `evaluate.py` CLI. The multi-epoch training loop lives in the experiment notebook.

---

## 7. Limitations & Future Improvements

### Limitations

- **Low absolute fire performance.** The improved test Fire IoU is 0.1704 and recall is 0.2206. The model still misses most fire pixels and produces false positives.
- **Short, single-run training.** Only 5 and 12 epochs were run, with no learning-rate schedule, early stopping, or multi-seed variance estimate. The baseline run did not record a seed.
- **Limited geographic scope.** The dataset covers four scenes from a single region (New South Wales, Australia, per the dataset audit). Cross-region generalization is untested.
- **Extreme imbalance.** Fire is ~3.39% of pixels; weighted CE and Dice improve recall but do not solve the problem.
- **Accuracy is misleading.** Background accounts for ~96.61% of pixels, so a near-constant predictor already scores above 0.93 accuracy.
- **No calibration or post-processing.** Predictions use a fixed 0.5 `argmax` threshold. Threshold sweeps, test-time augmentation, morphological cleanup, and minimum-fire-area filtering were not explored.
- **Deployment metrics are absent.** Latency, throughput, FLOPs, memory footprint, ONNX export, and quantization were not measured.
- **Historical notebook fragility.** The end-to-end notebook depends on Kaggle paths and two GPUs; several diagnostic cells are known to fail on rerun.
- **Evaluation granularity.** Metrics are aggregate pixel counts over the test scene; per-scene, per-patch, and confusion-matrix breakdowns were not saved.

### Future improvements

1. Train longer with cosine/step scheduling, early stopping, and multiple seeds; report mean ± std.
2. Tune the decision threshold on validation data and add test-time augmentation.
3. Add fire-aware sampling, focal/Tversky losses, or a two-stage coarse-to-fine detector.
4. Evaluate stronger segmentation backbones (attention U-Net, DeepLabv3+, SegFormer) with 12-channel input adaptation.
5. Perform leave-one-scene-out validation and test on additional geographic regions.
6. Add morphological cleanup and minimum-area constraints to reduce isolated false positives.
7. Export the trained model to ONNX, apply INT8 quantization, and benchmark CPU/edge latency.
8. Refactor notebook code into `train.py`, `evaluate.py`, and `predict.py` CLIs driven by `configs/baseline.yaml`.
9. Log per-epoch metrics to CSV/JSON, save confusion matrices, and add CI for the smoke tests.

---

## Acknowledgements

Dataset: **Sen2Fire** (Zenodo `10881058`, DOI `10.5281/zenodo.10881058`). This repository contains an independent PyTorch implementation and experiment record prepared for an academic deep learning course.
