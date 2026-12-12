"""Modul Model CNN Sen2Fire.

Menyediakan implementasi arsitektur neural network untuk segmentasi semantik
kebakaran multispektral (U-Net 2D).
"""

from .unet import UNet, UNet2D

__all__ = ["UNet", "UNet2D"]
