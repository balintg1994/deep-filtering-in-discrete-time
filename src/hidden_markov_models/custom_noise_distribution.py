from __future__ import annotations

from abc import ABC, abstractmethod

import tensorflow as tf


class CustomNoiseDistribution(ABC):
    @abstractmethod
    def sample(self, n_samples: int) -> tf.Tensor:
        pass
