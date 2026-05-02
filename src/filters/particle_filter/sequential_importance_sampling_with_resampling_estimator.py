from __future__ import annotations

import logging
import time
from typing import List

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tqdm import tqdm

from src.filters.base_filter import BaseFilter, FitMetaData, PredictionMetaData
from src.hidden_markov_models.interface import HiddenMarkovModel
from src.models.custom_errors import DimensionError
from src.models.data_set import DataSet
from src.models.filtering_prediction import FilteringPrediction
from src.models.quantile_level import QuantileLevel

logger = logging.getLogger(__name__)


class SISREstimator(BaseFilter):
    def __init__(
        self,
        time_grid: tf.Tensor,
        quantile_levels: List[QuantileLevel],
        number_of_particles: int,
        hidden_markov_model: HiddenMarkovModel,
    ) -> None:
        super().__init__(
            time_grid=time_grid,
            quantile_levels=quantile_levels,
        )
        self.number_of_particles = number_of_particles
        self.hidden_markov_model = hidden_markov_model
        self.__cond_mean_SISR: np.ndarray | None = None
        self.__cond_quantiles_SISR: dict[QuantileLevel, np.ndarray[float]] | None = None
        self.__elligible_observations_for_prediction: tf.Tensor | None = None

    def build_model(self) -> None:
        # The SIS-R particle filter does not require building a TensorFlow model.
        pass

    def _compute_importance_weights(
        self,
        current_state_before_resampling: tf.Tensor,
        current_observation: tf.Tensor,
        dt: float,
    ) -> tf.Tensor:
        log_density = (
            self.hidden_markov_model.log_of_conditional_pdf_of_observation_given_state(
                current_state_before_resampling=current_state_before_resampling,
                current_observation=current_observation,
                dt=dt,
            )
        )
        log_density = tf.reshape(log_density, self.number_of_particles)
        log_sum_exp = tf.reduce_logsumexp(log_density)
        weights = tf.exp(log_density - log_sum_exp)
        if tf.reduce_min(weights) < 1e-8:
            logger.info("Clipping small weights to 1e-8. ")
            weights = tf.clip_by_value(weights, 1e-8, 1.0)
            weights /= tf.reduce_sum(weights)
        return weights

    def compute_quantile_for_fixed_time_step(
        self,
        particles: tf.Tensor,
        quantile_level: QuantileLevel,
    ) -> tf.Tensor:
        particle_axis = 0
        sorted_particles = tf.sort(
            particles, axis=particle_axis
        )  # Shape: (n_particles, state_dim)

        quantile_float = quantile_level.value * self.number_of_particles
        quantile_idx = tf.cast(tf.floor(quantile_float), tf.int32)  # Shape: (), scalar
        quantile_idx = tf.clip_by_value(quantile_idx, 0, self.number_of_particles - 1)

        quantile = sorted_particles[quantile_idx, :]  # Shape: (state_dim,)
        return quantile

    def fit(self, dataset: DataSet | tf.data.Dataset, **kwargs) -> None:
        if isinstance(dataset, tf.data.Dataset):
            msg = "The SIS-R particle filter only supports custom DataSet objects. No tf.data.Dataset can be used. "  # noqa: E501
            raise ValueError(msg)

        logger.info("Starting to fit the SIS-R particle filter.")

        start_time = time.time()

        self.__cond_mean_SISR: np.ndarray | None = None
        self.__cond_quantiles_SISR: dict[QuantileLevel, np.ndarray[float]] | None = None
        self.__elligible_observations_for_prediction: tf.Tensor = dataset.observations

        self._ensure_state_dimension_of_dataset_matches_state_dimension_of_hidden_markov_model(
            dataset
        )

        cond_mean_SISR_all_observations = []
        cond_quantiles_SISR_all_observations = {ql: [] for ql in self.quantile_levels}

        # List of observation tensors of shape [n_time_steps, obs_dim].
        # Length of list is n_samples.
        all_observations = tf.unstack(dataset.observations, axis=0)
        n_observation_paths = len(all_observations)
        for i, observation_path in enumerate(all_observations):
            logger.info(f"Observation Path {i + 1} out of {n_observation_paths}")
            filtering_distribution_statistics_for_observation_path = (
                self._fit_for_one_observation_path(
                    time_grid=dataset.time_grid, observation_path=observation_path
                )
            )
            cond_mean_SISR_all_observations.append(
                filtering_distribution_statistics_for_observation_path[
                    "conditional-means"
                ]
            )
            for ql in self.quantile_levels:
                cond_quantiles_SISR_all_observations[ql].append(
                    filtering_distribution_statistics_for_observation_path[
                        "conditional-quantiles"
                    ][ql]
                )

        cond_mean_SISR_all_observations = tf.stack(
            cond_mean_SISR_all_observations, axis=0
        )  # shape: [n_observations, n_time_steps, state_dim]
        cond_quantiles_SISR_all_observations = {
            ql: tf.stack(value, axis=0)
            for ql, value in cond_quantiles_SISR_all_observations.items()
        }

        self.__cond_mean_SISR = (
            cond_mean_SISR_all_observations.numpy()
        )  # Shape: [n_observations, n_time_steps, state_dim]
        self.__cond_quantiles_SISR = {
            ql: cond_quantiles_SISR_all_observations[ql].numpy()
            for ql in self.quantile_levels
        }

        end_time = time.time()
        self._latest_fit_metadata = FitMetaData(
            estimator_name=type(self).__name__,
            elapsed_seconds=end_time - start_time,
            executed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        logger.info("Fitting of SIS-R particle filter completed.")

    def _fit_for_one_observation_path(
        self,
        time_grid: tf.Tensor,
        observation_path: tf.Tensor,
    ) -> dict[str, tf.Tensor]:
        simulated_states_after_resampling_path = (
            self._simulate_latent_state_path_for_one_observation_path(
                time_grid=time_grid,
                observation_path=observation_path,
            )
        )
        cond_means = tf.reduce_mean(
            simulated_states_after_resampling_path, axis=0
        )  # shape: [n_time_steps, state_dim]
        cond_quantiles = {}  # dict of tensors, each of shape [n_time_steps, state_dim]
        for ql in self.quantile_levels:
            cond_quantiles_for_ql = []
            for k, _current_time in enumerate(time_grid):
                quantile_at_level_ql_and_time_k = (
                    self.compute_quantile_for_fixed_time_step(
                        particles=simulated_states_after_resampling_path[:, k, :],
                        quantile_level=ql,
                    )
                )
                cond_quantiles_for_ql.append(quantile_at_level_ql_and_time_k)
            cond_quantiles[ql] = tf.stack(cond_quantiles_for_ql, axis=0)

        return {
            "conditional-means": cond_means,
            "conditional-quantiles": cond_quantiles,
        }

    def _simulate_latent_state_path_for_one_observation_path(
        self,
        time_grid: tf.Tensor,
        observation_path: tf.Tensor,
    ) -> tf.Tensor:
        n_time_steps = time_grid.shape[0]
        for k, current_time in tqdm(enumerate(time_grid), total=n_time_steps):
            current_observation = self._extract_observation_at_time_k(
                observations=observation_path,
                k=k,
            )
            if k == 0:
                dt = tf.cast(
                    time_grid[1] - time_grid[0], dtype=tf.keras.backend.floatx()
                )
                current_states_before_resampling = (
                    self.hidden_markov_model.initial_state_distribution.sample(
                        self.number_of_particles
                    )
                )  # shape: (n_particles, state_dim)
                current_states_after_resampling = self._resample_states(
                    current_observation=current_observation,
                    current_states_before_resampling=current_states_before_resampling,
                    dt=dt,
                )
                simulated_states_after_resampling = current_states_after_resampling
                simulated_states_after_resampling_path = tf.reshape(
                    current_states_after_resampling,
                    [
                        self.number_of_particles,
                        1,
                        self.hidden_markov_model.state_dim,
                    ],
                )
            else:
                # Shape: (n_particles, state_dim)
                previous_time = time_grid[k - 1]
                dt = tf.cast(
                    current_time - previous_time, dtype=tf.keras.backend.floatx()
                )
                state_noise = self._sample_from_state_noise_distribution()

                current_states_before_resampling = (
                    self.hidden_markov_model.apply_state_transition(
                        previous_state=simulated_states_after_resampling,
                        state_noise=state_noise,
                        dt=dt,
                        previous_time=previous_time,
                    )
                )  # Shape: (n_particles, state_dim)
                simulated_states_after_resampling = self._resample_states(
                    current_observation=current_observation,
                    current_states_before_resampling=current_states_before_resampling,
                    dt=dt,
                )
                simulated_states_after_resampling_path = tf.concat(
                    [
                        simulated_states_after_resampling_path,
                        tf.reshape(
                            simulated_states_after_resampling,
                            [
                                self.number_of_particles,
                                1,
                                self.hidden_markov_model.state_dim,
                            ],
                        ),
                    ],
                    axis=1,
                )

        # shape: [n_particles, n_time_steps, state_dim]
        return simulated_states_after_resampling_path

    def _resample_states(
        self,
        current_observation: tf.Tensor,
        current_states_before_resampling: tf.Tensor,
        dt: float,
    ) -> tf.Tensor:
        weights = self._compute_importance_weights(
            current_state_before_resampling=current_states_before_resampling,
            current_observation=current_observation,
            dt=dt,
        )  # Shape: (n_particles, )
        current_state_after_resampling = self._resample_using_weights(
            state_before_resampling=current_states_before_resampling,
            weights=weights,
        )
        return current_state_after_resampling

    def _ensure_state_dimension_of_dataset_matches_state_dimension_of_hidden_markov_model(  # noqa: E501
        self, dataset: DataSet
    ) -> None:
        if self.hidden_markov_model.state_dim != dataset.state_dim:
            raise DimensionError(
                f"The state dimension of the received dataset is {dataset.state_dim} and does not match the state dimension of the underlying Hidden Markov Model which is {self.hidden_markov_model.state_dim}. "  # noqa: E501
            )

    def _resample_using_weights(
        self,
        state_before_resampling: tf.Tensor,
        weights: tf.Tensor,
    ) -> tf.Tensor:
        assert weights.shape == (self.number_of_particles,)
        categorical_distribution = tfp.distributions.Categorical(probs=weights)
        resampled_indices = categorical_distribution.sample(
            self.number_of_particles
        )  # Shape: (n_particles, )
        tf.debugging.assert_greater_equal(
            tf.reduce_min(resampled_indices), tf.constant(0, dtype=tf.int32)
        )
        tf.debugging.assert_less(
            tf.reduce_max(resampled_indices),
            tf.constant(self.number_of_particles, dtype=tf.int32),
        )
        state_after_resampling = tf.gather(
            state_before_resampling, resampled_indices
        )  # Shape: (n_particles, state_dim)
        return state_after_resampling

    def _sample_from_state_noise_distribution(self):
        state_dim = self.hidden_markov_model.state_dim
        noise = self.hidden_markov_model.noise_distribution.sample(
            self.number_of_particles
        )  # Shape: (n_particles, noise_dim)
        state_noise = tf.reshape(
            noise[:, :state_dim],
            [self.number_of_particles, state_dim],
        )  # Shape: (n_particles, state_dim)
        return state_noise

    def _extract_observation_at_time_k(
        self,
        observations: tf.Tensor,
        k: int,  # shape: [n_time_steps, obs_dim]
    ) -> tf.Tensor:
        return tf.reshape(
            observations[k, :], self.hidden_markov_model.observation_dim
        )  # Shape: (obs_dim, )

    def predict(
        self,
        observations: tf.Tensor,
        no_prediction_for_first_n_time_steps: int | None = None,
        **kwargs,
    ) -> FilteringPrediction:
        logger.info("Making predictions using SIS-R.")
        if (observations != self.__elligible_observations_for_prediction).numpy().all():
            msg = "SIS-R only supports in-sample prediction. The provided dataset is not consistent with the dataset used in the last call of the 'fit' method. "  # noqa: E501
            raise ValueError(msg)

        conditional_mean = self.__cond_mean_SISR
        conditional_quantiles = self.__cond_quantiles_SISR

        if no_prediction_for_first_n_time_steps:
            input_time_steps = observations.shape[1]
            output_time_steps = input_time_steps - no_prediction_for_first_n_time_steps
            conditional_mean = conditional_mean[:, -output_time_steps:, :]
            conditional_quantiles = {
                k: v[:, -output_time_steps:, :]
                for k, v in conditional_quantiles.items()
            }

        predictions = FilteringPrediction.from_arrays(
            conditional_mean=conditional_mean,
            conditional_quantiles=conditional_quantiles,
        )
        self._latest_prediction_metadata = PredictionMetaData(
            estimator_name=type(self).__name__,
            elapsed_seconds=self.get_latest_fit_metadata().elapsed_seconds,
            executed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        return predictions
