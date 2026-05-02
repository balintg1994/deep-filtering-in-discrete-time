from abc import ABC, abstractmethod

import pandas as pd

from src.examples.utilities.performance_metrics.aggregation.latent_dimension.frobenius_norm_computer import (  # noqa: E501
    NormalizedFrobeniusNormComputer,
)
from src.examples.utilities.performance_metrics.aggregation.monte_carlo_dimension.empirical_statistics_computer import (  # noqa: E501
    EmpiricalStatisticsComputer,
)
from src.examples.utilities.performance_metrics.aggregation.time_dimension.time_average_computer import (  # noqa: E501
    TimeAverageComputer,
)
from src.examples.utilities.performance_metrics.residual_computer import (
    AbsoluteResidualComputer,
    RelativeResidualComputer,
    ResidualComputer,
)


class ResidualStatisticsStrategy(ABC):
    residual_computer: ResidualComputer

    @abstractmethod
    def compute(
        self,
        predictions: pd.DataFrame,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        pass


class TimeAveragedAbsoluteResiduals(ResidualStatisticsStrategy):
    residual_computer = AbsoluteResidualComputer()
    time_average_computer = TimeAverageComputer()
    empirical_statistics_computer = EmpiricalStatisticsComputer()

    def compute(
        self,
        predictions: pd.DataFrame,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        residuals = self.residual_computer.compute(
            predictions=predictions,
            targets=targets,
        )
        time_averaged_residuals = self.time_average_computer.compute(residuals)
        return self.empirical_statistics_computer.compute(time_averaged_residuals)


class TimeAveragedRelativeResiduals(ResidualStatisticsStrategy):
    residual_computer = RelativeResidualComputer()
    time_average_computer = TimeAverageComputer()
    empirical_statistics_computer = EmpiricalStatisticsComputer()

    def compute(
        self,
        predictions: pd.DataFrame,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        residuals = self.residual_computer.compute(
            predictions=predictions,
            targets=targets,
        )
        time_averaged_residuals = self.time_average_computer.compute(residuals)
        return self.empirical_statistics_computer.compute(time_averaged_residuals)


class TimeAveragedNormalizedFrobeniusNormOfAbsoluteResiduals(
    ResidualStatisticsStrategy
):
    residual_computer = AbsoluteResidualComputer()
    norm_computer = NormalizedFrobeniusNormComputer()
    time_average_computer = TimeAverageComputer()
    empirical_statistics_computer = EmpiricalStatisticsComputer()

    def compute(
        self,
        predictions: pd.DataFrame,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        residuals = self.residual_computer.compute(
            predictions=predictions,
            targets=targets,
        )
        frobenius_norms = self.norm_computer.compute(residuals)
        time_averaged_frobenius_norms = self.time_average_computer.compute(
            frobenius_norms
        )
        return self.empirical_statistics_computer.compute(time_averaged_frobenius_norms)


class TimeAveragedNormalizedFrobeniusNormOfRelativeResiduals(
    ResidualStatisticsStrategy
):
    residual_computer = RelativeResidualComputer()
    norm_computer = NormalizedFrobeniusNormComputer()
    time_average_computer = TimeAverageComputer()
    empirical_statistics_computer = EmpiricalStatisticsComputer()

    def compute(
        self,
        predictions: pd.DataFrame,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        residuals = self.residual_computer.compute(
            predictions=predictions,
            targets=targets,
        )
        frobenius_norms = self.norm_computer.compute(residuals)
        time_averaged_frobenius_norms = self.time_average_computer.compute(
            frobenius_norms
        )
        return self.empirical_statistics_computer.compute(time_averaged_frobenius_norms)
