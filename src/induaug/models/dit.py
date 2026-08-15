"""Conditioned latent DiT with reference tokens, spatial control, and mask head."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import torch
from torch import Tensor, nn


def timestep_embedding(timesteps: Tensor, dimension: int, max_period: int = 10_000) -> Tensor:
    """Sinusoidal timestep embedding used by diffusion transformers."""

    half = dimension // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=timesteps.device, dtype=torch.float32)
        / max(1, half)
    )
    arguments = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)
    embedding = torch.cat([torch.cos(arguments), torch.sin(arguments)], dim=1)
    if dimension % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=1)
    return embedding


def position_embedding_2d(height: int, width: int, dimension: int, device: torch.device) -> Tensor:
    if dimension % 4 != 0:
        raise ValueError("hidden size must be divisible by four for 2-D sinusoidal positions")
    quarter = dimension // 4
    omega = torch.exp(
        -math.log(10_000)
        * torch.arange(quarter, device=device, dtype=torch.float32)
        / max(1, quarter)
    )
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    x = x.reshape(-1, 1) * omega.reshape(1, -1)
    y = y.reshape(-1, 1) * omega.reshape(1, -1)
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=1).unsqueeze(0)


def modulate(value: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return value * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


@dataclass
class DiTOutput:
    noise: Tensor
    mask_logits: Tensor


class IndustrialConditionEncoder(nn.Module):
    """Encode product/part/material/process/defect ids plus severity and bbox."""

    def __init__(
        self,
        category_sizes: Mapping[str, int],
        hidden_size: int,
        continuous_dim: int = 5,
    ):
        super().__init__()
        self.field_names = tuple(sorted(category_sizes))
        self.embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(int(category_sizes[name]), hidden_size)
                for name in self.field_names
            }
        )
        self.continuous_dim = continuous_dim
        self.continuous = nn.Sequential(
            nn.Linear(continuous_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.output = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, hidden_size))

    def forward(self, categorical: Mapping[str, Tensor], continuous: Tensor) -> Tensor:
        missing = [name for name in self.field_names if name not in categorical]
        if missing:
            raise KeyError("missing categorical condition fields: " + ", ".join(missing))
        if continuous.ndim != 2 or continuous.shape[1] != self.continuous_dim:
            raise ValueError("continuous condition must have shape [B, %d]" % self.continuous_dim)
        value = self.continuous(continuous.float())
        for name in self.field_names:
            value = value + self.embeddings[name](categorical[name].long())
        return self.output(value)


class AdaLNZeroBlock(nn.Module):
    """DiT block with reference cross-attention and a small trainable adapter."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float, adapter_rank: int):
        super().__init__()
        self.norm_self = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.self_attention = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm_cross = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.cross_attention = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_size),
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 7 * hidden_size))
        self.adapter = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, adapter_rank),
            nn.SiLU(),
            nn.Linear(adapter_rank, hidden_size),
        )
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def forward(self, tokens: Tensor, condition: Tensor, reference: Optional[Tensor]) -> Tensor:
        shift_self, scale_self, gate_self, gate_cross, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation(condition).chunk(7, dim=1)
        )
        normalized = modulate(self.norm_self(tokens), shift_self, scale_self)
        attention, _ = self.self_attention(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + gate_self.unsqueeze(1) * attention
        if reference is not None:
            cross, _ = self.cross_attention(
                self.norm_cross(tokens), reference, reference, need_weights=False
            )
            tokens = tokens + gate_cross.unsqueeze(1) * cross
        tokens = tokens + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm_mlp(tokens), shift_mlp, scale_mlp)
        )
        return tokens + self.adapter(tokens)


class IndustrialDiT(nn.Module):
    """Latent industrial generator core.

    The module predicts both diffusion noise and a pixel-aligned defect mask.
    A real deployment supplies latents through a separately licensed VAE.
    """

    def __init__(
        self,
        latent_channels: int = 4,
        hidden_size: int = 384,
        depth: int = 8,
        num_heads: int = 6,
        patch_size: int = 2,
        category_sizes: Mapping[str, int] = None,
        continuous_dim: int = 5,
        mlp_ratio: float = 4.0,
        adapter_rank: int = 48,
    ):
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if hidden_size % 4:
            raise ValueError("hidden_size must be divisible by four")
        self.latent_channels = latent_channels
        self.hidden_size = hidden_size
        self.patch_size = patch_size
        category_sizes = category_sizes or {
            "product": 64,
            "part": 128,
            "material": 32,
            "process": 64,
            "defect": 128,
        }
        self.patch_embed = nn.Conv2d(
            latent_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )
        self.reference_embed = nn.Conv2d(
            latent_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )
        self.spatial_embed = nn.Conv2d(1, hidden_size, kernel_size=patch_size, stride=patch_size)
        self.condition_encoder = IndustrialConditionEncoder(
            category_sizes, hidden_size, continuous_dim
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.SiLU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.blocks = nn.ModuleList(
            [AdaLNZeroBlock(hidden_size, num_heads, mlp_ratio, adapter_rank) for _ in range(depth)]
        )
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.noise_head = nn.Linear(hidden_size, patch_size * patch_size * latent_channels)
        self.mask_head = nn.Linear(hidden_size, patch_size * patch_size)
        nn.init.zeros_(self.noise_head.weight)
        nn.init.zeros_(self.noise_head.bias)
        nn.init.zeros_(self.mask_head.weight)
        nn.init.zeros_(self.mask_head.bias)

    def _tokens(self, feature_map: Tensor) -> Tensor:
        return feature_map.flatten(2).transpose(1, 2)

    def _unpatchify(self, tokens: Tensor, channels: int, grid: Tuple[int, int]) -> Tensor:
        batch, _, _ = tokens.shape
        gh, gw = grid
        p = self.patch_size
        value = tokens.reshape(batch, gh, gw, p, p, channels)
        return value.permute(0, 5, 1, 3, 2, 4).reshape(batch, channels, gh * p, gw * p)

    def forward(
        self,
        noisy_latent: Tensor,
        timesteps: Tensor,
        categorical: Mapping[str, Tensor],
        continuous: Tensor,
        reference_latent: Optional[Tensor] = None,
        spatial_control: Optional[Tensor] = None,
    ) -> DiTOutput:
        if noisy_latent.ndim != 4 or noisy_latent.shape[1] != self.latent_channels:
            raise ValueError("noisy_latent must have shape [B, C, H, W]")
        _, _, height, width = noisy_latent.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("latent spatial size must be divisible by patch_size")
        embedded = self.patch_embed(noisy_latent)
        grid = embedded.shape[-2], embedded.shape[-1]
        tokens = self._tokens(embedded)
        tokens = tokens + position_embedding_2d(
            grid[0], grid[1], self.hidden_size, tokens.device
        ).to(tokens.dtype)
        if spatial_control is not None:
            if spatial_control.shape[1] != 1 or spatial_control.shape[-2:] != (height, width):
                raise ValueError("spatial_control must have shape [B, 1, H, W]")
            tokens = tokens + self._tokens(self.spatial_embed(spatial_control.float()))
        reference = None
        if reference_latent is not None:
            if reference_latent.shape[1:] != noisy_latent.shape[1:]:
                raise ValueError("reference_latent must match latent C/H/W")
            reference_map = self.reference_embed(reference_latent)
            reference = self._tokens(reference_map)
            reference = reference + position_embedding_2d(
                grid[0], grid[1], self.hidden_size, tokens.device
            ).to(tokens.dtype)
        condition = self.condition_encoder(categorical, continuous)
        condition = condition + self.time_mlp(
            timestep_embedding(timesteps, self.hidden_size).to(condition.dtype)
        )
        for block in self.blocks:
            tokens = block(tokens, condition, reference)
        shift, scale = self.final_modulation(condition).chunk(2, dim=1)
        tokens = modulate(self.final_norm(tokens), shift, scale)
        noise = self._unpatchify(self.noise_head(tokens), self.latent_channels, grid)
        mask_logits = self._unpatchify(self.mask_head(tokens), 1, grid)
        return DiTOutput(noise=noise, mask_logits=mask_logits)

    def freeze_backbone_for_adapters(self) -> Dict[str, int]:
        """Freeze the base and train condition/control/adapters plus output heads."""

        trainable_fragments = (
            "condition_encoder",
            "time_mlp",
            "reference_embed",
            "spatial_embed",
            "modulation",
            "adapter",
            "final_",
            "noise_head",
            "mask_head",
        )
        for name, parameter in self.named_parameters():
            parameter.requires_grad = any(fragment in name for fragment in trainable_fragments)
        trainable = sum(
            parameter.numel() for parameter in self.parameters() if parameter.requires_grad
        )
        total = sum(parameter.numel() for parameter in self.parameters())
        return {"trainable": trainable, "total": total, "frozen": total - trainable}
