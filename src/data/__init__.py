"""Modul Data Sen2Fire.

Menyediakan implementasi class Dataset PyTorch (Sen2FireDataset) untuk memuat
citra multispektral Sentinel-2 dan ground truth binary wildfire masks.
"""

from .dataset import Sen2FireDataset

__all__ = ["Sen2FireDataset"]
