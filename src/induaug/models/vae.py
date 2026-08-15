"""Latent codec interface kept separate from model-license choices."""

from __future__ import annotations

from typing import Protocol

from torch import Tensor


class LatentCodec(Protocol):
    def encode(self, image: Tensor) -> Tensor:
        """Encode a normalized image tensor into a latent tensor."""

    def decode(self, latent: Tensor) -> Tensor:
        """Decode a latent tensor into a normalized image tensor."""


class IdentityLatentCodec:
    """Testing codec; useful for tiny examples, not a production image VAE."""

    def encode(self, image: Tensor) -> Tensor:
        return image

    def decode(self, latent: Tensor) -> Tensor:
        return latent
