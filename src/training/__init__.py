"""Modul Training Sen2Fire.

Menyediakan fungsi loss (WeightedCrossEntropyLoss) dan utilitas pelatihan
untuk segmentasi kebakaran hutan.
"""

from .losses import WeightedCrossEntropyLoss, get_loss_criterion

__all__ = ["WeightedCrossEntropyLoss", "get_loss_criterion"]
