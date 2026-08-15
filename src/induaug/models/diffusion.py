"""Forward diffusion and deterministic/stochastic DDIM sampling."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

from .dit import IndustrialDiT


def _extract(values: Tensor, timesteps: Tensor, target: Tensor) -> Tensor:
    output = values.gather(0, timesteps.long())
    return output.reshape(timesteps.shape[0], *([1] * (target.ndim - 1))).to(target.dtype)


class DiffusionSchedule(nn.Module):
    def __init__(self, timesteps: int = 1_000, beta_start: float = 1e-4, beta_end: float = 0.02):
        super().__init__()
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        cumulative = torch.cumprod(alphas, dim=0)
        self.timesteps = timesteps
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", cumulative)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(cumulative))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - cumulative))

    def q_sample(
        self, clean: Tensor, timesteps: Tensor, noise: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        noise = torch.randn_like(clean) if noise is None else noise
        noisy = _extract(self.sqrt_alphas_cumprod, timesteps, clean) * clean
        noisy = noisy + _extract(self.sqrt_one_minus_alphas_cumprod, timesteps, clean) * noise
        return noisy, noise

    def predict_clean(self, noisy: Tensor, timesteps: Tensor, predicted_noise: Tensor) -> Tensor:
        alpha = _extract(self.sqrt_alphas_cumprod, timesteps, noisy)
        sigma = _extract(self.sqrt_one_minus_alphas_cumprod, timesteps, noisy)
        return (noisy - sigma * predicted_noise) / alpha.clamp_min(1e-6)


class DDIMSampler:
    def __init__(self, schedule: DiffusionSchedule):
        self.schedule = schedule

    @torch.inference_mode()
    def sample(
        self,
        model: IndustrialDiT,
        shape: Sequence[int],
        categorical: Mapping[str, Tensor],
        continuous: Tensor,
        reference_latent: Optional[Tensor] = None,
        spatial_control: Optional[Tensor] = None,
        steps: int = 50,
        eta: float = 0.0,
        initial_noise: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        if steps < 2 or steps > self.schedule.timesteps:
            raise ValueError("steps must be in [2, schedule.timesteps]")
        device = continuous.device
        latent = (
            torch.randn(*shape, device=device) if initial_noise is None else initial_noise.clone()
        )
        timeline = torch.linspace(self.schedule.timesteps - 1, 0, steps, device=device).long()
        last_mask = torch.zeros(shape[0], 1, shape[2], shape[3], device=device)
        for index, timestep in enumerate(timeline):
            batch_t = torch.full((shape[0],), int(timestep.item()), device=device, dtype=torch.long)
            output = model(
                latent, batch_t, categorical, continuous, reference_latent, spatial_control
            )
            alpha = self.schedule.alphas_cumprod[timestep].to(device=device, dtype=latent.dtype)
            if index + 1 < len(timeline):
                previous_alpha = self.schedule.alphas_cumprod[timeline[index + 1]].to(
                    device=device, dtype=latent.dtype
                )
            else:
                previous_alpha = torch.ones((), device=device, dtype=latent.dtype)
            predicted_clean = (latent - torch.sqrt(1.0 - alpha) * output.noise) / torch.sqrt(
                alpha
            ).clamp_min(1e-6)
            variance = ((1.0 - previous_alpha) / (1.0 - alpha)) * (1.0 - alpha / previous_alpha)
            sigma = eta * torch.sqrt(variance.clamp_min(0.0))
            direction = (
                torch.sqrt((1.0 - previous_alpha - sigma * sigma).clamp_min(0.0)) * output.noise
            )
            random_noise = torch.randn_like(latent) if eta > 0.0 else torch.zeros_like(latent)
            latent = torch.sqrt(previous_alpha) * predicted_clean + direction + sigma * random_noise
            last_mask = output.mask_logits.sigmoid()
        return latent, last_mask
