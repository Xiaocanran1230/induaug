"""Few-shot generation backends."""

from .base import FewShotGenerator
from .residual import ResidualFewShotGenerator

__all__ = ["FewShotGenerator", "ResidualFewShotGenerator"]
