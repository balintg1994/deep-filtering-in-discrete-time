from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.constants import (
    CONDITIONAL_MEAN_NAME,
    CONDITIONAL_QUANTILE_NAME,
)
from src.models.converter import NumpyToPandasConverter
from src.models.quantile_level import QuantileLevel


@dataclass
class FilteringPrediction:
    # MultiIndex (sample_id, dim), columns: t0, t1, ...
    conditional_mean: pd.DataFrame
    conditional_quantiles: dict[QuantileLevel, pd.DataFrame]

    @classmethod
    def from_arrays(
        cls,
        conditional_mean: np.ndarray,
        conditional_quantiles: dict[QuantileLevel, np.ndarray],
    ) -> FilteringPrediction:
        return FilteringPrediction(
            conditional_mean=cls._convert_to_df(conditional_mean),
            conditional_quantiles={
                k: cls._convert_to_df(v) for k, v in conditional_quantiles.items()
            },
        )

    @staticmethod
    def _convert_to_df(results: np.ndarray) -> pd.DataFrame:
        return NumpyToPandasConverter.to_df(results)

    def to_dict(self) -> dict:
        return {
            CONDITIONAL_MEAN_NAME: self.conditional_mean.reset_index().to_dict(
                orient="list"
            ),
            CONDITIONAL_QUANTILE_NAME: {
                f"q_{q.value}": df.reset_index().to_dict(orient="list")
                for q, df in self.conditional_quantiles.items()
            },
        }
