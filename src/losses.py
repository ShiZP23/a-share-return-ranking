"""Loss functions for return regression and cross-sectional ranking (Rank-IC)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE over valid stocks in a daily cross-section batch [B, N]."""
    diff2 = (pred - target) ** 2 * mask
    return diff2.sum() / (mask.sum() + 1e-8)


def cross_sectional_ic_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Negative cross-sectional Pearson correlation averaged over days in batch [B, N].

    Differentiable surrogate for Rank-IC that operates directly on each trading day's cross-section.
    """
    m = mask
    cnt = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    p_mean = (pred * m).sum(dim=1, keepdim=True) / cnt
    t_mean = (target * m).sum(dim=1, keepdim=True) / cnt

    p_c = (pred - p_mean) * m
    t_c = (target - t_mean) * m

    cov = (p_c * t_c).sum(dim=1)
    p_std = torch.sqrt((p_c ** 2).sum(dim=1) + 1e-8)
    t_std = torch.sqrt((t_c ** 2).sum(dim=1) + 1e-8)
    ic = cov / (p_std * t_std + 1e-8)
    return -ic.mean()


def pairwise_ranking_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    temp: float = 1.0,
    margin_weight: bool = False,
) -> torch.Tensor:
    """Pairwise logistic ranking loss from course slides (Slide 8):
        l_ij = log(1 + exp(-sign(y_i - y_j) * (s_i - s_j) / temp))
    Computed over all valid pairs (i, j) within each trading day [B, N].
    """
    # pred, target, mask: [B, N]
    s_diff = (pred.unsqueeze(2) - pred.unsqueeze(1)) / temp  # [B, N, N]
    y_diff = target.unsqueeze(2) - target.unsqueeze(1)       # [B, N, N]
    q = torch.sign(y_diff)                                   # in {-1, 0, +1}

    pair_mask = mask.unsqueeze(2) * mask.unsqueeze(1) * (q != 0).float()
    loss_mat = F.softplus(-q * s_diff)
    if margin_weight:
        # Optionally upweight pairs with larger return gaps
        w = y_diff.abs()
        loss_mat = loss_mat * w
        return (loss_mat * pair_mask).sum() / ((w * pair_mask).sum() + 1e-8)
    return (loss_mat * pair_mask).sum() / (pair_mask.sum() + 1e-8)


def combined_ic_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    mse_weight: float = 50.0,
) -> torch.Tensor:
    """Joint loss optimizing cross-sectional IC while keeping predictions calibrated in return scale."""
    return cross_sectional_ic_loss(pred, target, mask) + mse_weight * masked_mse_loss(pred, target, mask)


def listnet_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    temp_y: float = 0.02,
    temp_s: float = 1.0,
) -> torch.Tensor:
    """Cross-sectional ListNet loss (KL / cross-entropy between softmaxed target & predicted distributions)."""
    neg_inf = torch.tensor(-1e9, device=pred.device, dtype=pred.dtype)
    y_masked = torch.where(mask > 0.5, target / temp_y, neg_inf)
    s_masked = torch.where(mask > 0.5, pred / temp_s, neg_inf)

    p_true = torch.softmax(y_masked, dim=1)
    log_p_pred = torch.log_softmax(s_masked, dim=1)
    loss = -(p_true * log_p_pred).sum(dim=1)
    return loss.mean()


def combined_ic_rank_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    mse_weight: float = 40.0,
    rank_weight: float = 0.25,
) -> torch.Tensor:
    """Hybrid loss combining differentiable IC, ListNet top-heavy ranking, and MSE calibration."""
    return (
        cross_sectional_ic_loss(pred, target, mask)
        + rank_weight * listnet_loss(pred, target, mask)
        + mse_weight * masked_mse_loss(pred, target, mask)
    )
