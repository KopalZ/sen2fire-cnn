"""Evaluation metrics for Sen2Fire wildfire semantic segmentation.

Implements pixel-level confusion matrix calculation and computes
Fire Precision, Recall, F1-Score, IoU, and mean IoU (mIoU).
"""

from typing import Dict, Optional, Tuple, Union
import torch


def compute_pixel_confusion_matrix(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 2,
) -> torch.Tensor:
    """Computes a pixel-level confusion matrix of shape (num_classes, num_classes).

    Matrix structure:
        cm[target_class, predicted_class]
    For binary segmentation (0: background, 1: fire):
        cm[1, 1] = True Positive (TP) for fire
        cm[0, 1] = False Positive (FP) for fire
        cm[1, 0] = False Negative (FN) for fire
        cm[0, 0] = True Negative (TN) for fire / True Positive for background

    Parameters
    ----------
    preds : torch.Tensor
        Predicted class indices of shape (B, H, W) or (H, W).
    targets : torch.Tensor
        Ground truth class indices of shape (B, H, W) or (H, W).
    num_classes : int, default=2
        Number of classes.

    Returns
    -------
    torch.Tensor
        Confusion matrix of shape (num_classes, num_classes) with dtype torch.int64.
    """
    preds_flat = preds.detach().reshape(-1).to(torch.int64)
    targets_flat = targets.detach().reshape(-1).to(torch.int64)

    # Valid mask in case of ignore_index
    valid = (targets_flat >= 0) & (targets_flat < num_classes) & (preds_flat >= 0) & (preds_flat < num_classes)
    targets_valid = targets_flat[valid]
    preds_valid = preds_flat[valid]

    indices = targets_valid * num_classes + preds_valid
    bincount = torch.bincount(indices, minlength=num_classes * num_classes)
    return bincount.reshape(num_classes, num_classes)


class PixelMetrics:
    """Accumulator for pixel-level semantic segmentation metrics over batches/epochs.

    Computes:
    - Fire IoU (Intersection-over-Union)
    - Fire Precision
    - Fire Recall
    - Fire F1-Score
    - Background IoU
    - Mean IoU (mIoU) across all classes
    """

    def __init__(self, num_classes: int = 2, eps: float = 1e-7):
        self.num_classes = num_classes
        self.eps = eps
        self.confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    def reset(self) -> None:
        """Resets the accumulated confusion matrix to zero."""
        self.confusion_matrix.zero_()

    @torch.no_grad()
    def update(
        self,
        outputs: torch.Tensor,
        targets: torch.Tensor,
    ) -> Dict[str, float]:
        """Accumulates confusion matrix counts from a batch and returns batch metrics.

        Parameters
        ----------
        outputs : torch.Tensor
            Model logits of shape (B, num_classes, H, W) or class predictions of shape (B, H, W).
        targets : torch.Tensor
            Ground truth class indices of shape (B, H, W).

        Returns
        -------
        Dict[str, float]
            Batch-level metrics dictionary.
        """
        if outputs.ndim == 4:
            preds = torch.argmax(outputs, dim=1)
        else:
            preds = outputs

        batch_cm = compute_pixel_confusion_matrix(
            preds=preds,
            targets=targets,
            num_classes=self.num_classes,
        )

        self.confusion_matrix += batch_cm.to(self.confusion_matrix.device)
        return self._calculate_from_cm(batch_cm)

    def _calculate_from_cm(self, cm: torch.Tensor) -> Dict[str, float]:
        """Calculates metrics from a given confusion matrix."""
        cm_float = cm.to(torch.float64)

        # Binary confusion elements for Fire (Class 1)
        tp = cm_float[1, 1].item()
        fp = cm_float[0, 1].item()
        fn = cm_float[1, 0].item()
        tn = cm_float[0, 0].item()

        # Fire metrics
        fire_precision = tp / (tp + fp + self.eps)
        fire_recall = tp / (tp + fn + self.eps)
        fire_f1 = 2.0 * (fire_precision * fire_recall) / (fire_precision + fire_recall + self.eps)
        fire_iou = tp / (tp + fp + fn + self.eps)

        # Background metrics (Class 0)
        bg_iou = tn / (tn + fp + fn + self.eps)

        # Mean IoU
        miou = (fire_iou + bg_iou) / 2.0

        return {
            "fire_iou": float(fire_iou),
            "fire_f1": float(fire_f1),
            "fire_precision": float(fire_precision),
            "fire_recall": float(fire_recall),
            "bg_iou": float(bg_iou),
            "miou": float(miou),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }

    def compute(self) -> Dict[str, float]:
        """Calculates global accumulated metrics across all seen batches."""
        return self._calculate_from_cm(self.confusion_matrix)

    def summary(self) -> str:
        """Returns a formatted string summary of accumulated metrics."""
        m = self.compute()
        return (
            f"Fire IoU: {m['fire_iou']:.4f} | "
            f"Fire F1: {m['fire_f1']:.4f} | "
            f"Fire Precision: {m['fire_precision']:.4f} | "
            f"Fire Recall: {m['fire_recall']:.4f} | "
            f"mIoU: {m['miou']:.4f} | "
            f"(TP={m['tp']:,}, FP={m['fp']:,}, FN={m['fn']:,}, TN={m['tn']:,})"
        )


def calculate_batch_metrics(
    outputs: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 2,
    eps: float = 1e-7,
) -> Dict[str, float]:
    """Helper function to calculate segmentation metrics on a single batch."""
    tracker = PixelMetrics(num_classes=num_classes, eps=eps)
    return tracker.update(outputs, targets)
