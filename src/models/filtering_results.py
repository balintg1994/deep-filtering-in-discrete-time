from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import NewType

import pandas as pd
from regex import regex as re

from src.constants import (
    CONDITIONAL_MEAN_NAME,
    CONDITIONAL_QUANTILE_NAME,
    DIM_NAME,
    SAMPLE_ID_NAME,
)
from src.models.custom_errors import DuplicateFileError, InconsistentFileError
from src.models.filtering_prediction import FilteringPrediction
from src.models.quantile_level import QuantileLevel

logger = logging.getLogger(__name__)

EstimatorName = NewType("EstimatorName", str)


@dataclass(frozen=True)
class FilteringPredictionByEstimator:
    predictions: dict[EstimatorName, FilteringPrediction]

    def save_to_csv(self, directory_path: Path) -> None:
        directory_path.mkdir(parents=True, exist_ok=True)

        for estimator_name, prediction in self.predictions.items():
            prediction.conditional_mean.to_csv(
                directory_path / f"{CONDITIONAL_MEAN_NAME}_{estimator_name}_df.csv"
            )
            for (
                quantile_level,
                quantile_value_predictions,
            ) in prediction.conditional_quantiles.items():
                standardised_quantile_level = f"{quantile_level.value:.2f}".replace(
                    ".", "_"
                )
                quantile_value_predictions.to_csv(
                    directory_path
                    / rf"{CONDITIONAL_QUANTILE_NAME}_{standardised_quantile_level}_{estimator_name}_df.csv"  # noqa: E501
                )

    @staticmethod
    def load_from_csv(directory_path: Path) -> FilteringPredictionByEstimator:
        mean_files_regular_expression_pattern = re.compile(
            rf"^{CONDITIONAL_MEAN_NAME}_(.+?)_df\.csv$"
        )
        quantile_files_regular_expression_pattern = re.compile(
            rf"^{CONDITIONAL_QUANTILE_NAME}_(\d+_\d+)_(.+?)_df\.csv$"
        )

        mean_files_found, quantile_files_found = (
            FilteringPredictionByEstimator._collect_mean_and_quantile_files(
                directory_path=directory_path,
                mean_files_regular_expression_pattern=mean_files_regular_expression_pattern,
                quantile_files_regular_expression_pattern=quantile_files_regular_expression_pattern,
            )
        )

        FilteringPredictionByEstimator._ensure_mean_file_found_for_at_least_one_estimator(
            mean_files_found=mean_files_found
        )
        FilteringPredictionByEstimator._ensure_mean_and_quantile_files_found_for_the_same_estimators(
            mean_files_found=mean_files_found,
            quantile_files_found=quantile_files_found,
        )

        predictions: dict[EstimatorName, FilteringPrediction] = {}
        for estimator_name, mean_df in mean_files_found.items():
            corresponding_quantiles = quantile_files_found[estimator_name]
            predictions[estimator_name] = FilteringPrediction(
                conditional_mean=mean_df,
                conditional_quantiles=corresponding_quantiles,
            )

        return FilteringPredictionByEstimator(predictions=predictions)

    @staticmethod
    def _ensure_mean_file_found_for_at_least_one_estimator(
        mean_files_found: dict[EstimatorName, pd.DataFrame],
    ) -> None:
        if not mean_files_found:
            raise FileNotFoundError("No conditional mean files found.")

    @staticmethod
    def _ensure_mean_and_quantile_files_found_for_the_same_estimators(
        mean_files_found: dict[EstimatorName, pd.DataFrame],
        quantile_files_found: dict[EstimatorName, dict[QuantileLevel, pd.DataFrame]],
    ):
        same_estimators = set(mean_files_found.keys()) == set(
            quantile_files_found.keys()
        )
        if not same_estimators:
            msg = "The directory contains mean and quantile files that are not consistent, i.e. for at least one estimator either the mean or the quantile file is present but not the other one. "  # noqa: E501
            raise InconsistentFileError(msg)

    @staticmethod
    def _collect_mean_and_quantile_files(
        directory_path: Path,
        mean_files_regular_expression_pattern: re.Pattern[str],
        quantile_files_regular_expression_pattern: re.Pattern[str],
    ) -> tuple[
        dict[EstimatorName, pd.DataFrame],
        dict[EstimatorName, dict[QuantileLevel, pd.DataFrame]],
    ]:
        mean_files_found: dict[EstimatorName, pd.DataFrame] = {}
        quantile_files_found: dict[EstimatorName, dict[QuantileLevel, pd.DataFrame]] = (
            defaultdict(dict)
        )
        for file in directory_path.glob("*.csv"):
            file_is_mean_match = mean_files_regular_expression_pattern.match(file.name)
            file_is_quantile_match = quantile_files_regular_expression_pattern.match(
                file.name
            )

            if file_is_mean_match:
                estimator_name = EstimatorName(file_is_mean_match.group(1))
                FilteringPredictionByEstimator._ensure_no_duplicate_mean_file_for_given_estimator(
                    estimator_name=estimator_name,
                    mean_files_found=mean_files_found,
                )
                mean_files_found[estimator_name] = pd.read_csv(
                    file, index_col=[SAMPLE_ID_NAME, DIM_NAME]
                )

            elif file_is_quantile_match:
                standardised_quantile_level, estimator_name = (
                    file_is_quantile_match.groups()
                )
                estimator_name = EstimatorName(estimator_name)
                quantile_level = QuantileLevel(
                    float(standardised_quantile_level.replace("_", "."))
                )
                quantile_files_found[estimator_name][quantile_level] = pd.read_csv(
                    file, index_col=[SAMPLE_ID_NAME, DIM_NAME]
                )
            else:
                msg = f"File named {file.name}.csv does not match the expected patterns for conditional mean files -- {mean_files_regular_expression_pattern} -- nor the expected patterns for conditional quantile files -- {quantile_files_regular_expression_pattern} --. Skipping {file.name}.csv."  # noqa: E501
                logger.warning(msg)
        return mean_files_found, quantile_files_found

    @staticmethod
    def _ensure_no_duplicate_mean_file_for_given_estimator(
        estimator_name: EstimatorName,
        mean_files_found: dict[EstimatorName, pd.DataFrame],
    ):
        if estimator_name in mean_files_found:
            raise DuplicateFileError(
                f"Duplicate mean file for estimator '{estimator_name}'. "
            )

    @property
    def n_estimators(self):
        return len(self.predictions)
