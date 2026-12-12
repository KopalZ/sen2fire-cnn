"""Modul Evaluasi Sen2Fire.

Menyediakan fungsi perhitungan matriks konfusi piksel dan metrik evaluasi
segmentasi kebakaran hutan (Fire IoU, F1-Score, Precision, Recall, mIoU).
"""

from .metrics import (
    PixelMetrics,
    calculate_batch_metrics,
    compute_pixel_confusion_matrix,
)

__all__ = [
    "PixelMetrics",
    "calculate_batch_metrics",
    "compute_pixel_confusion_matrix",
]
