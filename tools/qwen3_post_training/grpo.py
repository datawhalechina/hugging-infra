from __future__ import annotations

import torch

GRPO_CLIP_EPS = 0.2
ADVANTAGE_EPS = 1e-6


def group_advantage(
    rewards: torch.Tensor, eps: float = ADVANTAGE_EPS
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """rewards: [batch, group]. Return advantage, mean and population std."""
    if rewards.ndim != 2:
        raise ValueError("rewards must be [batch, group]")
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True, unbiased=False)
    advantages = (rewards - mean) / (std + eps)
    zero_variance = std.squeeze(1) <= eps
    advantages = torch.where(zero_variance.unsqueeze(1), torch.zeros_like(advantages), advantages)
    return advantages, mean.squeeze(1), std.squeeze(1)


def grpo_clip_loss(
    old_logprobs: torch.Tensor,
    new_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_eps: float = GRPO_CLIP_EPS,
) -> dict[str, torch.Tensor]:
    """Token-level objective with one scalar group advantage per completion."""
    if old_logprobs.shape != new_logprobs.shape or old_logprobs.shape != response_mask.shape:
        raise ValueError("logprobs and response_mask must align")
    ratio = torch.exp(new_logprobs - old_logprobs)
    if not torch.isfinite(ratio).all():
        raise ValueError("Nonfinite policy ratio; refuse silent gradient clipping in log space")
    expanded_advantage = advantages.unsqueeze(-1).expand_as(ratio)
    unclipped = ratio * expanded_advantage
    clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    clipped = clipped_ratio * expanded_advantage
    objective = torch.minimum(unclipped, clipped)
    clip_fraction = ((ratio - clipped_ratio).abs() > 1e-8).to(torch.float32)
    mask = response_mask.to(torch.float32)
    denom = mask.sum().clamp_min(1.0)
    return {
        "loss": -(objective * mask).sum() / denom,
        "ratio": ratio.detach(),
        "clip_fraction": (clip_fraction * mask).sum() / denom,
    }


def policy_logprob_change(
    old_logprobs: torch.Tensor, new_logprobs: torch.Tensor, response_mask: torch.Tensor
) -> torch.Tensor:
    mask = response_mask.to(torch.float32)
    return ((old_logprobs - new_logprobs) * mask).sum() / mask.sum().clamp_min(1.0)
