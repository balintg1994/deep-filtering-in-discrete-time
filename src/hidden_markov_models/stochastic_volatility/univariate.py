from __future__ import annotations

from dataclasses import dataclass

import tensorflow as tf
import tensorflow_probability as tfp

from src.hidden_markov_models.custom_noise_distribution import CustomNoiseDistribution
from src.hidden_markov_models.interface import HiddenMarkovModel
from src.models.gaussian_distribution_parameters import (
    UnivariateGaussianDistributionParameters,
)


@dataclass
class StochasticVolatilityModelParameters:
    initial_state_distribution_parameters: UnivariateGaussianDistributionParameters
    state_noise_parameters: UnivariateGaussianDistributionParameters
    observation_noise_parameters: UnivariateGaussianDistributionParameters
    correlation_state_and_observation_noise: float
    asset_mean_return: float
    volatility_of_hidden_state: float
    mean_reversion_level_for_latent_state: float


class StochasticVolatilityModel(HiddenMarkovModel):
    _OBSERVATION_DIM = 1
    _STATE_DIM = 1

    def __init__(self, parameters: StochasticVolatilityModelParameters) -> None:
        self._parameters = parameters
        self.initial_state_distribution = FoldedUnivariateNormalDistribution(
            parameters_base_distribution=self._parameters.initial_state_distribution_parameters
        )
        self._dtype = tf.keras.backend.floatx()
        self.noise_distribution = tfp.distributions.MultivariateNormalTriL(
            loc=tf.constant(
                [
                    self._parameters.state_noise_parameters.mean,
                    self._parameters.observation_noise_parameters.mean,
                ],
                dtype=self._dtype,
            ),
            scale_tril=tf.linalg.cholesky(
                tf.constant(
                    [
                        [
                            self._parameters.state_noise_parameters.std**2,
                            self._parameters.correlation_state_and_observation_noise
                            * self._parameters.state_noise_parameters.std
                            * self._parameters.observation_noise_parameters.std,
                        ],
                        [
                            self._parameters.correlation_state_and_observation_noise
                            * self._parameters.state_noise_parameters.std
                            * self._parameters.observation_noise_parameters.std,
                            self._parameters.observation_noise_parameters.std**2,
                        ],
                    ],
                    dtype=self._dtype,
                ),
            ),
        )

    @property
    def observation_dim(self) -> int:
        return self._OBSERVATION_DIM

    @property
    def state_dim(self) -> int:
        return self._STATE_DIM

    def apply_state_transition(
        self,
        previous_state: tf.Tensor,
        state_noise: tf.Tensor,
        dt: tf.Tensor,
        previous_time: tf.Tensor,
    ) -> tf.Tensor:
        mean_reversion = tf.cast(
            self._parameters.mean_reversion_level_for_latent_state, dtype=self._dtype
        )
        drift = (mean_reversion - previous_state) * dt

        volatility_of_hidden_state = tf.cast(
            self._parameters.volatility_of_hidden_state, dtype=self._dtype
        )
        diffusion = volatility_of_hidden_state * (
            tf.sqrt(previous_state) * state_noise * tf.sqrt(dt)
        )

        new_state = previous_state + drift + diffusion
        new_state = tf.abs(new_state)

        return new_state  # Shape: [n_samples, 1]

    def apply_observation_model(
        self,
        current_state: tf.Tensor,
        observation_noise: tf.Tensor,
        dt: tf.Tensor,
    ) -> tf.Tensor:
        drift = self._compute_drift_for_asset_price(current_state=current_state, dt=dt)
        diffusion = current_state * observation_noise * tf.sqrt(dt)

        new_log_return = drift + diffusion

        return new_log_return  # Shape: [n_samples, 1]

    def _compute_drift_for_asset_price(
        self,
        current_state: tf.Tensor,
        dt: tf.Tensor,
    ) -> tf.Tensor:
        mu = tf.cast(self._parameters.asset_mean_return, dtype=self._dtype)
        drift = (mu - tf.cast(0.5, dtype=self._dtype) * tf.square(current_state)) * dt
        return drift

    def log_of_conditional_pdf_of_observation_given_state(
        self,
        current_state_before_resampling: tf.Tensor,
        current_observation: tf.Tensor,
        dt: float,
    ) -> tf.Tensor:
        dt = tf.constant(dt, dtype=self._dtype)
        mean = self._compute_drift_for_asset_price(
            current_state=current_state_before_resampling,
            dt=dt,
        )
        scale = current_state_before_resampling * tf.sqrt(dt)

        conditional_distribution = tfp.distributions.Normal(
            loc=tf.constant(mean, dtype=self._dtype),
            scale=tf.constant(scale, dtype=self._dtype),
        )
        return conditional_distribution.log_prob(current_observation)


class FoldedUnivariateNormalDistribution(CustomNoiseDistribution):
    def __init__(
        self,
        parameters_base_distribution: UnivariateGaussianDistributionParameters,
    ) -> None:
        dtype = tf.keras.backend.floatx()
        self.base_distribution = tfp.distributions.Normal(
            loc=tf.constant(parameters_base_distribution.mean, dtype=dtype),
            scale=tf.constant(parameters_base_distribution.std, dtype=dtype),
        )

    def sample(self, n_samples: int) -> tf.Tensor:
        x_tilde = self.base_distribution.sample((n_samples, 1))
        return tf.abs(x_tilde)
