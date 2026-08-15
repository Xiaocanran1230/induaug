"""Joint diffusion, label, background, and boundary training objective."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .diffusion import DiffusionSchedule
from .dit import IndustrialDiT


@dataclass(frozen=True)
class ObjectiveWeights:
    diffusion: float = 1.0
    mask: float = 0.35
    background: float = 0.20
    boundary: float = 0.10


class IndustrialDiffusionObjective(nn.Module):
    def __init__(self, schedule: DiffusionSchedule, weights: ObjectiveWeights = None):
        super().__init__()
        self.schedule = schedule
        self.weights = weights or ObjectiveWeights()

    @staticmethod
    def _boundary_loss(prediction: Tensor, target: Tensor) -> Tensor:
        pred_dx = prediction[..., :, 1:] - prediction[..., :, :-1]
        pred_dy = prediction[..., 1:, :] - prediction[..., :-1, :]
        target_dx = target[..., :, 1:] - target[..., :, :-1]
        target_dy = target[..., 1:, :] - target[..., :-1, :]
        return F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)

    def forward(
        self,
        model: IndustrialDiT,
        clean_latent: Tensor,
        target_mask: Tensor,
        categorical: Mapping[str, Tensor],
        continuous: Tensor,
        reference_latent: Optional[Tensor] = None,
        spatial_control: Optional[Tensor] = None,
        timesteps: Optional[Tensor] = None,
        noise: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        batch = clean_latent.shape[0]
        if timesteps is None:
            timesteps = torch.randint(
                0, self.schedule.timesteps, (batch,), device=clean_latent.device
            )
        noisy, target_noise = self.schedule.q_sample(clean_latent, timesteps, noise)
        output = model(noisy, timesteps, categorical, continuous, reference_latent, spatial_control)
        if target_mask.shape[-2:] != output.mask_logits.shape[-2:]:
            target_mask = F.interpolate(
                target_mask.float(), output.mask_logits.shape[-2:], mode="nearest"
            )
        target_mask = target_mask.float().clamp(0.0, 1.0)
        diffusion_loss = F.mse_loss(output.noise, target_noise)
        mask_loss = F.binary_cross_entropy_with_logits(output.mask_logits, target_mask)
        predicted_clean = self.schedule.predict_clean(noisy, timesteps, output.noise)
        outside = 1.0 - target_mask
        background_loss = (
            (predicted_clean - clean_latent).abs() * outside
        ).sum() / outside.sum().clamp_min(1.0)
        boundary_loss = self._boundary_loss(output.mask_logits.sigmoid(), target_mask)
        total = (
            self.weights.diffusion * diffusion_loss
            + self.weights.mask * mask_loss
            + self.weights.background * background_loss
            + self.weights.boundary * boundary_loss
        )
        return {
            "loss": total,
            "diffusion": diffusion_loss.detach(),
            "mask": mask_loss.detach(),
            "background": background_loss.detach(),
            "boundary": boundary_loss.detach(),
        }
