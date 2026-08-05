"""
CISPO: Clipped Importance Sampling Policy Optimization.

Key idea: keep PPO's trust region on the importance ratio, but route the
gradient through log π_θ (REINFORCE-style) with the clipped IS ratio as a
DETACHED coefficient. No tokens are dropped — out-of-range tokens still
contribute to the loss, they just contribute with a clipped coefficient.

Compared to PPO clip:
  - PPO (`grpo_clip_kl_loss`): gradient flows through r. Clipping zeros the
    gradient on half the tokens (the "harmful direction" cases). Large ratios
    amplify gradient magnitude up to the clip threshold.
  - CISPO: gradient flows only through log π_θ. Per-token gradient magnitude
    is bounded by |clip(r) * A|, so it can't explode on extreme ratios. All
    tokens with loss_mask=True contribute.

Compared to ratio_loss (dial-rl legacy):
  - ratio_loss hard-masks tokens with r outside [token_mask_low, token_mask_high].
    Those tokens are dropped from the PG entirely.
  - CISPO keeps those tokens with the clipped coefficient — you get a gradient
    pulling log π_θ in the right direction, just bounded.

Use via CustomLossConfig:
    [trainer.loss]
    type = "custom"
    import_path = "prime_rl.trainer.rl.cispo_loss.cispo_loss_fn"
    [trainer.loss.kwargs]
    eps_low = 0.2
    eps_high = 0.28   # DAPO-style asymmetric clip to counter entropy collapse
    kl_tau = 0.0
"""

import torch
from torch import Tensor

from prime_rl.trainer.rl.loss import LossInputs, LossOutputs


def _safe_mean(values: Tensor, mask: Tensor) -> Tensor:
    denom = torch.clamp_min(mask.sum(), 1)
    return values[mask].sum() / denom


def cispo_loss_fn(
    inputs: LossInputs,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    kl_tau: float = 0.0,
    kl_estimator: str = "k3",  # "k3" (r - log_r - 1) | "log_r_squared" (Kimi-K2.5 / IPO style)
    adv_tau: float = 1.0,
    normalize_per_sequence: bool = False,
) -> LossOutputs:
    trainer_logprobs = inputs.trainer_logprobs
    inference_logprobs = inputs.inference_logprobs
    advantages = inputs.advantages
    loss_mask = inputs.loss_mask

    log_r = trainer_logprobs - inference_logprobs
    r = torch.exp(log_r)
    k3_kl = r - log_r - 1  # always logged for diagnostics; matches `mismatch_kl` metric

    scaled_adv = adv_tau * advantages

    # CISPO coefficient: clipped importance ratio × advantage, detached.
    # Gradient flows only through trainer_logprobs; per-token gradient magnitude
    # is bounded by |clip(r) × A|, so extreme ratios can't amplify updates.
    clipped_r = torch.clamp(r, 1.0 - eps_low, 1.0 + eps_high)
    coeff = clipped_r * scaled_adv
    policy_loss = -(coeff.detach() * trainer_logprobs)[loss_mask].sum()

    # KL penalty. Gradient flows through log_r. Applied on all trainable tokens
    # to anchor the policy toward π_old.
    if kl_estimator == "k3":
        kl_term = k3_kl
    elif kl_estimator == "log_r_squared":
        kl_term = log_r ** 2  # Kimi-K2.5 / IPO-style symmetric quadratic penalty
    else:
        raise ValueError(f"Unknown kl_estimator: {kl_estimator!r}. Must be 'k3' or 'log_r_squared'.")
    kl_loss = kl_tau * kl_term[loss_mask].sum()

    loss = policy_loss + kl_loss

    if normalize_per_sequence:
        loss = loss / torch.clamp_min(loss_mask.sum(), 1)

    denom = torch.clamp_min(loss_mask.sum(), 1)
    clip_low_flag = (r < 1.0 - eps_low) & loss_mask
    clip_high_flag = (r > 1.0 + eps_high) & loss_mask

    metrics = {
        "mismatch_kl": _safe_mean(k3_kl, loss_mask),
        "clip_fraction_low": clip_low_flag.sum().float() / denom,
        "clip_fraction_high": clip_high_flag.sum().float() / denom,
        "kl_penalty_loss": kl_tau * _safe_mean(kl_term, loss_mask),
        "advantage": _safe_mean(advantages, loss_mask),
    }

    return LossOutputs(loss=loss, metrics=metrics)
