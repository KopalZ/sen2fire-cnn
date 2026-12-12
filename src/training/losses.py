"""Loss functions for Sen2Fire wildfire semantic segmentation.

Provides configurable Weighted CrossEntropyLoss designed for addressing extreme
pixel-level class imbalance (background vs wildfire pixels).
"""

from typing import List, Optional, Union
import torch
import torch.nn as nn


class WeightedCrossEntropyLoss(nn.Module):
    """Weighted Cross-Entropy Loss for imbalanced semantic segmentation.

    Parameters
    ----------
    weight : Optional[Union[List[float], torch.Tensor]], default=None
        Per-class manual rescaling weight (e.g. [1.0, 10.0] for background vs fire).
        If a list or tuple is passed, it is converted to a float32 tensor.
    ignore_index : int, default=-100
        Specifies a target value that is ignored and does not contribute to the input gradient.
    reduction : str, default='mean'
        Specifies the reduction to apply to the output: 'none' | 'mean' | 'sum'.
    """

    def __init__(
        self,
        weight: Optional[Union[List[float], torch.Tensor]] = None,
        ignore_index: int = -100,
        reduction: str = "mean",
    ):
        super().__init__()
        if weight is not None and not isinstance(weight, torch.Tensor):
            weight = torch.tensor(weight, dtype=torch.float32)

        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None

        self.criterion = nn.CrossEntropyLoss(
            weight=self.weight,
            ignore_index=ignore_index,
            reduction=reduction,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Computes cross entropy loss.

        Parameters
        ----------
        logits : torch.Tensor
            Raw predicted logits of shape (B, num_classes, H, W).
        targets : torch.Tensor
            Ground truth class indices of shape (B, H, W) with dtype torch.long.

        Returns
        -------
        torch.Tensor
            Scalar loss tensor.
        """
        # Ensure criterion's weight tensor matches logits device if dynamic
        if self.weight is not None and self.criterion.weight.device != logits.device:
            self.criterion.weight = self.weight.to(logits.device)

        return self.criterion(logits, targets)


def get_loss_criterion(
    loss_type: str = "weighted_ce",
    class_weights: Optional[List[float]] = None,
    **kwargs,
) -> nn.Module:
    """Factory helper to instantiate loss function from configuration."""
    if loss_type.lower() in ("weighted_ce", "weighted_cross_entropy", "ce"):
        return WeightedCrossEntropyLoss(weight=class_weights, **kwargs)
    raise ValueError(f"Unsupported loss type: '{loss_type}'. Expected 'weighted_ce'.")
