import pandas as pd

from src.examples.utilities.performance_metrics.statistics_strategy import (
    ResidualStatisticsStrategy,
)
from src.models.filtering_results import FilteringPredictionByEstimator


class ResidualStatisticsOrchestrator:
    def __init__(self, strategy: ResidualStatisticsStrategy):
        self.strategy = strategy

    def compute(
        self, filter_predictions: FilteringPredictionByEstimator, targets: pd.DataFrame
    ) -> pd.DataFrame:
        statistics = {}
        for estimator_name, predictions in filter_predictions.predictions.items():
            statistics[estimator_name] = self.strategy.compute(
                predictions=predictions.conditional_mean,
                targets=targets,
            )
        return pd.concat(statistics, axis=0).sort_index()
