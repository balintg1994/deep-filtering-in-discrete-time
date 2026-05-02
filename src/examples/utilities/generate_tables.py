from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.examples.utilities.performance_metrics.orchestrator import (
    ResidualStatisticsOrchestrator,
)
from src.examples.utilities.performance_metrics.statistics_strategy import (
    TimeAveragedAbsoluteResiduals,
    TimeAveragedNormalizedFrobeniusNormOfAbsoluteResiduals,
    TimeAveragedNormalizedFrobeniusNormOfRelativeResiduals,
    TimeAveragedRelativeResiduals,
)
from src.filters.base_filter import FitMetaData, PredictionMetaData
from src.models.filtering_results import FilteringPredictionByEstimator


def generate_computational_times_table(
    output_path: Path,
    tcn_estimator_fit_metadata: FitMetaData,
    tcn_estimator_predictions_metadata: PredictionMetaData,
    sisr_estimator_fit_metadata: FitMetaData | None = None,
) -> None:
    logging.info("Generating Computational Times Table. ")
    computational_times = {
        "TCN-filter-training": tcn_estimator_fit_metadata.elapsed_seconds,
        "TCN-filter-prediction": tcn_estimator_predictions_metadata.elapsed_seconds,
    }
    include_SISR_filter_results = sisr_estimator_fit_metadata is not None
    if include_SISR_filter_results:
        computational_times["SIS-R-filter"] = (
            sisr_estimator_fit_metadata.elapsed_seconds
        )
    computational_times = pd.DataFrame.from_dict(
        computational_times, orient="index", columns=["seconds"]
    ).T
    computational_times["TCN-filter-total"] = (
        computational_times["TCN-filter-training"]
        + computational_times["TCN-filter-prediction"]
    )
    computational_times.to_csv(output_path / "computational_times.csv")
    logging.info(
        f"Table successfully generated and exported to {output_path / 'computational_times.csv'}. "  # noqa: E501
    )


def generate_taar_statistics_table(
    output_path: Path,
    filter_predictions: FilteringPredictionByEstimator,
    targets: pd.DataFrame,
) -> None:
    logging.info("Generating TAAR Statistics Table. ")
    statistics_orchestrator = ResidualStatisticsOrchestrator(
        strategy=TimeAveragedAbsoluteResiduals()
    )
    taar_statistics = statistics_orchestrator.compute(
        filter_predictions=filter_predictions,
        targets=targets,
    )
    taar_statistics.to_csv(output_path / "taar_statistics.csv")
    logging.info(
        f"Table successfully generated and exported to {output_path / 'taar_statistics.csv'}. "  # noqa: E501
    )


def generate_tarr_statistics_table(
    output_path: Path,
    filter_predictions: FilteringPredictionByEstimator,
    targets: pd.DataFrame,
) -> None:
    logging.info("Generating TARR Statistics Table from paper. ")
    statistics_orchestrator = ResidualStatisticsOrchestrator(
        strategy=TimeAveragedRelativeResiduals()
    )
    tarr_statistics = statistics_orchestrator.compute(
        filter_predictions=filter_predictions,
        targets=targets,
    )
    tarr_statistics.to_csv(output_path / "tarr_statistics.csv")
    logging.info(
        f"Table successfully generated and exported to {output_path / 'tarr_statistics.csv'}. "  # noqa: E501
    )


def generate_tanfnar_statistics_table(
    output_path: Path,
    filter_predictions: FilteringPredictionByEstimator,
    targets: pd.DataFrame,
) -> None:
    logging.info("Generating TANFNAR Statistics Table. ")
    statistics_orchestrator = ResidualStatisticsOrchestrator(
        strategy=TimeAveragedNormalizedFrobeniusNormOfAbsoluteResiduals()
    )
    tanfnar_statistics = statistics_orchestrator.compute(
        filter_predictions=filter_predictions,
        targets=targets,
    )
    tanfnar_statistics.to_csv(output_path / "tanfnar_statistics.csv")
    logging.info(
        f"Table successfully generated and exported to {output_path / 'tanfnar_statistics.csv'}. "  # noqa: E501
    )


def generate_tanfnrr_statistics_table(
    output_path: Path,
    filter_predictions: FilteringPredictionByEstimator,
    targets: pd.DataFrame,
) -> None:
    logging.info("Generating TANFNRR Statistics Table. ")
    statistics_orchestrator = ResidualStatisticsOrchestrator(
        strategy=TimeAveragedNormalizedFrobeniusNormOfRelativeResiduals()
    )
    tanfnrr_statistics = statistics_orchestrator.compute(
        filter_predictions=filter_predictions,
        targets=targets,
    )
    tanfnrr_statistics.to_csv(output_path / "tanfnrr_statistics.csv")
    logging.info(
        f"Table successfully generated and exported to {output_path / 'tanfnrr_statistics.csv'}. "  # noqa: E501
    )
