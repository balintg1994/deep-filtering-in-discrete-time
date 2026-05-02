import matplotlib.pyplot as plt
import pandas as pd

from src.models.filtering_prediction import FilteringPrediction
from src.models.quantile_level import QuantileLevel

import logging

logger = logging.getLogger(__name__)


def plot_prediction_vs_target(
    cond_means: pd.DataFrame,
    cond_lower_quantiles: pd.DataFrame,
    cond_upper_quantiles: pd.DataFrame,
    target: pd.DataFrame,
    n_paths_to_plot: int,
    component_id: int,
) -> None:
    n_samples = cond_means.index.get_level_values("sample_id").nunique()
    if n_paths_to_plot > n_samples:
        msg = f"The requested number of paths to plot {n_paths_to_plot} exceeds the total number of Monte Carlo paths ({n_samples}). Replacing 'n_paths_to_plot' by {n_samples}. "
        logger.warning(msg)
        n_paths_to_plot = min(n_paths_to_plot, n_samples)

    cond_means_restricted = cond_means.loc[
        pd.IndexSlice[0 : n_paths_to_plot - 1, component_id], :
    ]
    cond_lower_quantiles_restricted = cond_lower_quantiles.loc[
        pd.IndexSlice[0 : n_paths_to_plot - 1, component_id], :
    ]
    cond_upper_quantiles_restricted = cond_upper_quantiles.loc[
        pd.IndexSlice[0 : n_paths_to_plot - 1, component_id], :
    ]

    targets_restricted = target.loc[
        pd.IndexSlice[0 : n_paths_to_plot - 1, component_id], :
    ]
    time = [int(c[1:]) for c in cond_means_restricted.columns]

    fig, ax = plt.subplots(figsize=(7, 5))
    for (sample_id, dim_id), row in cond_means_restricted.iterrows():
        ax.plot(time, row.values, label="Prediction", alpha=0.8)
        ax.fill_between(
            time,
            cond_lower_quantiles_restricted.xs((sample_id, dim_id)).values,
            cond_upper_quantiles_restricted.xs((sample_id, dim_id)).values,
            alpha=0.6,
        )
    for (_sample_id, _dim_id), row in targets_restricted.iterrows():
        ax.plot(time, row.values, label="True", alpha=0.8)

    ax.set_xlabel("Time step")
    ax.set_ylabel("Value")
    ax.set_title(f"{sample_id}-{dim_id}")
    ax.grid(True)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    plt.tight_layout()
    plt.show()


def generate_debug_plots(
    predictions: FilteringPrediction,
    targets: pd.DataFrame,
):
    latent_dim = targets.index.get_level_values("dim").nunique()

    for i in range(latent_dim):
        plot_prediction_vs_target(
            cond_means=predictions.conditional_mean,
            cond_lower_quantiles=predictions.conditional_quantiles[QuantileLevel(0.05)],
            cond_upper_quantiles=predictions.conditional_quantiles[QuantileLevel(0.95)],
            target=targets,
            n_paths_to_plot=1,
            component_id=i,
        )
