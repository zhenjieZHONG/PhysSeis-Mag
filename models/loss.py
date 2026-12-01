from typing import Tuple

import torch
import torch.nn as nn
from torch.nn import HuberLoss


class CELoss(nn.Module):
    """Cross-entropy loss."""

    _epsilon = 1e-6

    def __init__(self, weight=None) -> None:
        super().__init__()
        if weight is not None:
            weight = torch.tensor(weight, dtype=torch.float32)
        else:
            weight = torch.tensor(1.0, dtype=torch.float32)
        self.register_buffer("weight", weight)

    def forward(self, preds, targets):
        """Input shape: (N, C, L) or (N, Classes)."""
        loss = -targets * torch.log(preds + self._epsilon)
        loss *= self.weight
        loss = loss.sum(1).mean()
        return loss


class BCELoss(nn.Module):
    """Binary cross-entropy loss for phase-picking and detection."""

    _epsilon = 1e-6

    def __init__(self, weight=None) -> None:
        super().__init__()
        if weight is not None:
            weight = torch.tensor(weight, dtype=torch.float32)
        else:
            weight = torch.tensor(1.0, dtype=torch.float32)
        self.register_buffer("weight", weight)

    def forward(self, preds, targets):
        """Input shape: (N, C, L)."""
        loss = -(
            targets * torch.log(preds + self._epsilon)
            + (1 - targets) * torch.log(1 - preds + self._epsilon)
        )
        loss *= self.weight
        loss = loss.mean()
        return loss


class FocalLoss(nn.Module):
    """Multi-class focal loss."""

    _epsilon = 1e-6

    def __init__(self, gamma=2, weight=None, has_softmax=True):
        super().__init__()
        self.gamma = gamma
        if weight is not None:
            weight = torch.tensor(weight, dtype=torch.float32)
        else:
            weight = torch.tensor(1.0, dtype=torch.float32)
        self.register_buffer("weight", weight)
        self.has_softmax = has_softmax

    def forward(self, preds, targets):
        """Input shape: (N, C, L) or (N, Classes)."""
        if self.has_softmax:
            preds = torch.nn.functional.softmax(preds, dim=1)
        loss = -targets * torch.log(preds + self._epsilon)
        loss *= torch.pow((1 - preds), self.gamma)
        loss *= self.weight
        loss = loss.sum(1).mean()
        return loss


class BinaryFocalLoss(nn.Module):
    """Binary focal loss (expects sigmoid outputs as `preds`)."""

    _epsilon = 1e-6

    def __init__(self, gamma=2, alpha=1, weight=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        if weight is not None:
            weight = torch.tensor(weight, dtype=torch.float32)
        else:
            weight = torch.tensor(1.0, dtype=torch.float32)
        self.register_buffer("weight", weight)

    def forward(self, preds, targets):
        """Input shape: (N, C, L)."""
        loss = -(
            self.alpha
            * torch.pow((1 - preds), self.gamma)
            * targets
            * torch.log(preds + self._epsilon)
            + (1 - self.alpha)
            * torch.pow(preds, self.gamma)
            * (1 - targets)
            * torch.log(1 - preds + self._epsilon)
        )
        loss *= self.weight
        loss = loss.mean()
        return loss


class MSELoss(nn.Module):
    """Mean squared error loss."""

    def __init__(self, weight=None) -> None:
        super().__init__()
        if weight is not None:
            weight = torch.tensor(weight, dtype=torch.float32)
        else:
            weight = torch.tensor(1.0, dtype=torch.float32)
        self.register_buffer("weight", weight)

    def forward(self, preds, targets):
        """Input shape: (N, C, L) or (N, 1)."""
        loss = (preds - targets) ** 2
        loss *= self.weight
        loss = loss.mean()
        return loss


class CombinationLoss(nn.Module):
    """Weighted combination of multiple loss modules for multi-task learning."""

    def __init__(self, losses: list, losses_weights: list = None) -> None:
        super().__init__()

        assert len(losses) > 0

        if len(losses) == 1:
            raise ValueError(
                f"Expected number of losses >= 2, got {len(losses)}. "
                f"`CombinationLoss` requires at least two loss modules; use `{losses[0]}` instead."
            )

        if losses_weights is not None:
            assert len(losses) == len(losses_weights)
            self.losses_weights = losses_weights
        else:
            self.losses_weights = [1.0] * len(losses)

        self.losses = nn.ModuleList([Loss() for Loss in losses])

    def forward(self, preds: Tuple[torch.Tensor], targets: Tuple[torch.Tensor]):
        sum_loss = 0.0
        for pred, target, lossfn, weight in zip(
            preds, targets, self.losses, self.losses_weights
        ):
            sum_loss += lossfn(pred, target) * weight
        return sum_loss


class MousaviLoss(nn.Module):
    """
    Heteroscedastic uncertainty loss used by MagNet (Mousavi & Beroza, 2020)
    and dist-PT Network (Mousavi & Beroza, 2020).
    """

    def __init__(self):
        super().__init__()

    def forward(self, preds, targets):
        y_hat = preds[:, 0].reshape(-1, 1)
        s = preds[:, 1].reshape(-1, 1)
        loss = torch.sum(
            0.5 * torch.exp(-1 * s) * torch.square(torch.abs(targets - y_hat))
            + 0.5 * s
        )
        return loss