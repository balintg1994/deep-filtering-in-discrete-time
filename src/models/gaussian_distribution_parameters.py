from __future__ import annotations

from dataclasses import dataclass

from src.models.custom_errors import NonPositiveStdError


@dataclass(frozen=True)
class UnivariateGaussianDistributionParameters:
    mean: float
    std: float

    def __post_init__(self):
        self._ensure_positive_std()

    def _ensure_positive_std(self):
        if self.std <= 0:
            msg = f"Standard Deviation must be strictly positive. Received {self.std}. "
            raise NonPositiveStdError(msg)
