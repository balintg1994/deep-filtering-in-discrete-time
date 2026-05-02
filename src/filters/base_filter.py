from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import tensorflow as tf

from src.models.data_set import DataSet
from src.models.filtering_prediction import FilteringPrediction
from src.models.quantile_level import QuantileLevel

logging.basicConfig(level=logging.INFO)


class BaseFilter(ABC):
    def __init__(
        self,
        time_grid: tf.Tensor,
        quantile_levels: list[QuantileLevel],
    ) -> None:
        self.time_grid = time_grid
        self.n_time_steps = len(self.time_grid)
        self.quantile_levels = quantile_levels

        self.model = None
        self._latest_fit_metadata = None
        self._latest_prediction_metadata = None

    @abstractmethod
    def build_model(self):
        pass

    @abstractmethod
    def fit(
        self,
        dataset: DataSet | tf.data.Dataset,
        n_train_samples: int | None = None,
        batch_size: int | None = None,
        **kwargs,
    ) -> None:
        pass

    @abstractmethod
    def predict(self, observations: tf.Tensor, **kwargs) -> FilteringPrediction:
        pass

    def get_latest_fit_metadata(self) -> FitMetaData | None:
        return self._latest_fit_metadata

    def get_latest_prediction_metadata(self) -> PredictionMetaData | None:
        return self._latest_prediction_metadata


@dataclass
class FitMetaData:
    estimator_name: str
    elapsed_seconds: float
    executed_at: str

    def to_dict(self):
        return {
            "estimator_name": self.estimator_name,
            "elapsed_seconds": self.elapsed_seconds,
            "executed_at": self.executed_at,
        }

    @classmethod
    def from_dict(cls, dictionary: dict):
        return cls(
            estimator_name=dictionary["estimator_name"],
            elapsed_seconds=dictionary["elapsed_seconds"],
            executed_at=dictionary["executed_at"],
        )

    def to_json(self, filepath: Path):
        filepath = filepath / f"{self.estimator_name}_fit_metadata.json"
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_from_json(cls, filepath: Path, estimator_name: str):
        filepath = filepath / f"{estimator_name}_fit_metadata.json"
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)


@dataclass
class PredictionMetaData:
    estimator_name: str
    elapsed_seconds: float
    executed_at: str

    def to_dict(self):
        return {
            "estimator_name": self.estimator_name,
            "elapsed_seconds": self.elapsed_seconds,
            "executed_at": self.executed_at,
        }

    @classmethod
    def from_dict(cls, dictionary: dict):
        return cls(
            estimator_name=dictionary["estimator_name"],
            elapsed_seconds=dictionary["elapsed_seconds"],
            executed_at=dictionary["executed_at"],
        )

    def to_json(self, filepath: str | Path):
        filepath = filepath / f"{self.estimator_name}_prediction_metadata.json"
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_from_json(cls, filepath: Path, estimator_name: str):
        filepath = filepath / f"{estimator_name}_prediction_metadata.json"
        with open(filepath, "r") as f:
            data = json.load(f)
        return cls.from_dict(data)
