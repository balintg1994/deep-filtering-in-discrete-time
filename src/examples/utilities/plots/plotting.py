from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.constants import (
    CONDITIONAL_MEAN_NAME,
    SIS_R_PARTICLE_FILTER_NAME,
    TCN_FILTER_NAME,
)
from src.models.filtering_results import FilteringPredictionByEstimator
from src.models.quantile_level import QuantileLevel

logger = logging.getLogger(__name__)

ESTIMATOR_NAME_DICT = {
    TCN_FILTER_NAME: "TCN Filter",
    SIS_R_PARTICLE_FILTER_NAME: "SIS-R Particle Filter",
}
COLORS = {
    "target": "#FFA500",  # orange
    CONDITIONAL_MEAN_NAME: "#1f77b4",  # blue
    "confidence_interval": "#aec7e8",  # light blue
}


def set_plot_style():
    matplotlib.rcParams["font.family"] = "serif"
    sns.set_context("paper")
    sns.set_style(
        "whitegrid",
        {"axes.facecolor": ".95", "grid.color": ".85", "grid.linestyle": "--"},
    )
    plt.style.use("ggplot")


def plot_univariate_forecasts_comparison_on_random_samples(
    filter_predictions: FilteringPredictionByEstimator,
    target_df: pd.DataFrame,
    output_path: Path,
    n_samples: int = 5,
    seed: int | None = None,
):
    logger.info("Generating univariate forecast plot. ")

    set_plot_style()

    if seed is not None:
        np.random.seed(seed)

    sample_ids = np.random.choice(
        target_df.index.get_level_values("sample_id").unique(), n_samples, replace=False
    )
    n_timesteps = target_df.shape[1]
    time = np.arange(n_timesteps)

    first_prediction = next(iter(filter_predictions.predictions.values()))
    state_dim = first_prediction.conditional_mean.index.get_level_values(
        "dim"
    ).nunique()
    assert state_dim == 1, (
        "The function 'plot_forecasts_comparison_on_random_samples' \
        only supports one dimensional state space. "
    )

    fig, axes = plt.subplots(
        nrows=n_samples,
        ncols=filter_predictions.n_estimators,
        sharex=True,
        sharey=True,
        figsize=(16, 3 * n_samples),
    )
    fig.subplots_adjust(hspace=0.35, wspace=0.25)

    if axes.ndim == 1:
        axes = axes.reshape(-1, 1)

    for i, sample_id in enumerate(sample_ids):
        for dim in range(state_dim):
            row_index = i * state_dim + dim
            for j, (method_name, data) in enumerate(
                filter_predictions.predictions.items()
            ):
                ax = axes[row_index, j]

                target_series = target_df.loc[(sample_id, dim)].values
                predicted_mean_series = data.conditional_mean.loc[
                    (sample_id, dim)
                ].values
                predicted_lower_quantile_series = (
                    data.conditional_quantiles[QuantileLevel(0.05)]
                    .loc[(sample_id, dim)]
                    .values
                )
                predicted_upper_quantile_series = (
                    data.conditional_quantiles[QuantileLevel(0.95)]
                    .loc[(sample_id, dim)]
                    .values
                )

                ax.plot(
                    time,
                    target_series,
                    color=COLORS["target"],
                    linewidth=2,
                )
                ax.plot(
                    time,
                    predicted_mean_series,
                    color=COLORS[CONDITIONAL_MEAN_NAME],
                    linewidth=1.5,
                )
                ax.fill_between(
                    time,
                    predicted_lower_quantile_series,
                    predicted_upper_quantile_series,
                    color=COLORS["confidence_interval"],
                    alpha=0.4,
                )

                if row_index == 0:
                    ax.set_title(
                        ESTIMATOR_NAME_DICT[method_name], fontsize=18, fontweight="bold"
                    )

    fig.tight_layout()
    fig.savefig(output_path / "out_of_sample_forecast.pdf", dpi=600)
    logging.info(
        f"Figure successfully generated and exported to {output_path / 'out_of_sample_forecast.pdf'}. "  # noqa: E501
    )


def plot_multidimensional_covariance_matrix_forecasts_on_random_samples(
    filter_predictions: FilteringPredictionByEstimator,
    target_df: pd.DataFrame,
    output_path: Path,
    n_samples: int = 5,
    seed: int | None = None,
):
    logger.info("Generating multivariate forecast plot. ")

    set_plot_style()

    if seed is not None:
        np.random.seed(seed)

    sample_ids = np.random.choice(
        target_df.index.get_level_values("sample_id").unique(), n_samples, replace=False
    )
    n_timesteps = target_df.shape[1]
    time = np.arange(n_timesteps)

    first_prediction = next(iter(filter_predictions.predictions.values()))
    state_dim = first_prediction.conditional_mean.index.get_level_values(
        "dim"
    ).nunique()
    d = int(np.sqrt(state_dim))
    assert d**2 == state_dim, (
        "The function expects predictions \n for a square matrix valued process. "
    )

    n_estimators = filter_predictions.n_estimators
    n_rows = n_samples
    n_cols = n_estimators * state_dim

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        sharex=True,
        sharey=True,
        figsize=(3 * n_cols, 2.2 * n_rows),
    )
    fig.subplots_adjust(hspace=0.35, wspace=0.3)

    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    for method_idx, method_name in enumerate(filter_predictions.predictions.keys()):
        col_start = method_idx * state_dim
        col_end = col_start + state_dim - 1
        x_center = (
            axes[0, col_start].get_position().x0 + axes[0, col_end].get_position().x1
        ) / 2
        y_top = axes[0, col_start].get_position().y1 + 1.0
        fig.text(
            x_center,
            y_top,
            ESTIMATOR_NAME_DICT[method_name],
            ha="center",
            va="bottom",
            fontsize=18,
            fontweight="bold",
        )

    for plot_row, sample_id in enumerate(sample_ids):
        for component in range(state_dim):
            true_series = target_df.loc[(sample_id, component)].values
            for method_idx, (_method_name, data) in enumerate(
                filter_predictions.predictions.items()
            ):
                plot_col = method_idx * state_dim + component
                ax = axes[plot_row, plot_col]

                predicted_mean_series = data.conditional_mean.loc[
                    (sample_id, component)
                ].values
                predicted_lower_quantile_series = (
                    data.conditional_quantiles[QuantileLevel(0.05)]
                    .loc[(sample_id, component)]
                    .values
                )
                predicted_upper_quantile_series = (
                    data.conditional_quantiles[QuantileLevel(0.95)]
                    .loc[(sample_id, component)]
                    .values
                )

                ax.plot(time, true_series, color=COLORS["target"], linewidth=2)
                ax.plot(
                    time,
                    predicted_mean_series,
                    color=COLORS[CONDITIONAL_MEAN_NAME],
                    linewidth=1.5,
                )
                ax.fill_between(
                    time,
                    predicted_lower_quantile_series,
                    predicted_upper_quantile_series,
                    color=COLORS["confidence_interval"],
                    alpha=0.4,
                )

                if plot_row == 0:
                    i, j = divmod(component, d)
                    ax.set_title(rf"$\Sigma_{{{i + 1},{j + 1}}}$", fontsize=16)

    fig.tight_layout()
    fig.savefig(output_path / "out_of_sample_forecast.pdf", dpi=600)
    logging.info(
        f"Figure successfully generated and exported to {output_path / 'out_of_sample_forecast.pdf'}. "  # noqa: E501
    )
