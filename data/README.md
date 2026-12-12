# Data Management — Sen2Fire

This directory only contains the **split manifests** and documentation. The raw satellite archive and any processed arrays are intentionally excluded from Git.

## Dataset

| Item | Value |
| :--- | :--- |
| Name | Sen2Fire — *A Challenging Benchmark Dataset for Wildfire Detection using Sentinel Data* |
| Source | [Zenodo record 10881058](https://doi.org/10.5281/zenodo.10881058) |
| Archive | `Sen2Fire.zip` |
| Size | 6,346,737,700 bytes (~5.91 GiB) |
| MD5 | `135be2af2a8577c6deb12cbd7cc76c1a` |
| License | Not listed in the Zenodo metadata at audit time |

Each `.npz` patch contains a 512 × 512 × 12 Sentinel-2 image and a 512 × 512 binary fire mask.

## Splits

The manifests in `splits/` follow the official scene-based split and must not be shuffled across scenes:

| File | Patches | Scenes |
| :--- | ---: | :--- |
| `train.txt` | 1,458 | `scene1`, `scene2` |
| `val.txt` | 504 | `scene3` |
| `test.txt` | 504 | `scene4` |

## Directory layout

```text
data/
├── README.md        # This file
├── raw/             # Place Sen2Fire.zip here (git-ignored)
├── processed/       # Optional preprocessed arrays (git-ignored)
└── splits/          # Committed train/val/test manifests
```

## Download

```bash
mkdir -p data/raw
curl -L -o data/raw/Sen2Fire.zip \
  "https://zenodo.org/api/records/10881058/files/Sen2Fire.zip/content"
```

Check the archive before training:

```bash
python -c "import hashlib; p='data/raw/Sen2Fire.zip'; h=hashlib.md5(); [h.update(c) for c in iter(lambda: open(p,'rb').read(8*1024*1024), b'')]; print(h.hexdigest())"
```

Expected: `135be2af2a8577c6deb12cbd7cc76c1a`.

`Sen2FireDataset` can read patches directly from the ZIP, so extracting ~2,466 files to disk is optional.

## Storage policy

Raw data and checkpoints are kept out of version control because of size and licensing:

- `data/raw/*` and `data/processed/*` are git-ignored.
- `*.zip`, `*.npz`, rasters, and model weights are git-ignored.
- Only the lightweight split manifests and documentation are committed.
