from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuantileLevel:
    value: float

    def __post_init__(self):
        if not 0 < self.value < 1:
            raise ValueError("Quantile level must be between 0 and 1 (exclusive)")
