from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class ResidualComputer(ABC):
    @staticmethod
    def _ensure_match_expected_format(df: pd.DataFrame) -> None:
        assert df.index.nlevels == 2

    @staticmethod
    def _ensure_dfs_are_aligned(
        df_left: pd.DataFrame,
        df_right: pd.DataFrame,
    ) -> None:
        pd.testing.assert_index_equal(df_left.columns, df_right.columns)
        pd.testing.assert_index_equal(df_left.index, df_right.index)

    def compute(
        self,
        predictions: pd.DataFrame,
        targets: pd.DataFrame,
    ):
        self._ensure_match_expected_format(predictions)
        self._ensure_match_expected_format(targets)
        self._ensure_dfs_are_aligned(predictions, targets)
        return self._compute(
            predictions=predictions,
            targets=targets,
        )

    @staticmethod
    @abstractmethod
    def _compute(
        predictions: pd.DataFrame,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        pass


class AbsoluteResidualComputer(ResidualComputer):
    @staticmethod
    def _compute(
        predictions: pd.DataFrame,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        return np.abs(predictions - targets)


class RelativeResidualComputer(ResidualComputer):
    @staticmethod
    def _compute(
        predictions: pd.DataFrame,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        return np.abs((predictions - targets) / targets)
