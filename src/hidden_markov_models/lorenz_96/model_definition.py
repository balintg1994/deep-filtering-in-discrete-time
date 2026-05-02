from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import tensorflow as tf
import tensorflow_probability as tfp

from src.examples.lorenz96.parameters import STATE_DIM
from src.hidden_markov_models.custom_noise_distribution import CustomNoiseDistribution
from src.hidden_markov_models.interface import HiddenMarkovModel
from src.hidden_markov_models.lorenz_96.noise_distributions import (
    DeterministicVectorWithRandomComponentCorruptedWithGaussianNoise,
)


@dataclass
class Lorenz96Parameters:
    dim: int
    forcing_parameter: int
    noise_distribution: CustomNoiseDistribution
    observation_function: Callable[[tf.Tensor], tf.Tensor]
    log_of_conditional_pdf_of_observation_given_state: Callable[
        [tf.Tensor, tf.Tensor, float], tf.Tensor
    ]


class Lorenz96Model(HiddenMarkovModel):
    def __init__(self, parameters: Lorenz96Parameters) -> None:
        self.parameters = parameters
        self.initial_state_distribution = (
            DeterministicVectorWithRandomComponentCorruptedWithGaussianNoise(
                dimension=STATE_DIM,
                constant_base_value_for_vector=self.parameters.forcing_parameter,
            )
        )
        self.noise_distribution = self.parameters.noise_distribution
        # Runge-Kutta of order 5
        self.__ode_solver = tfp.math.ode.DormandPrince(atol=1e-6, rtol=1e-6)

    def _lorenz_96_ode(self, t: tf.Tensor, u: tf.Tensor) -> tf.Tensor:
        # u.shape = (n_samples, state_dim)
        u_im2 = tf.roll(u, shift=2, axis=-1)  # u_{i-2}
        u_im1 = tf.roll(u, shift=1, axis=-1)  # u_{i-1}
        u_ip1 = tf.roll(u, shift=-1, axis=-1)  # u_{i+1}

        dudt = (u_ip1 - u_im2) * u_im1 - u + self.parameters.forcing_parameter
        return dudt

    def apply_state_transition(
        self,
        previous_state: tf.Tensor,
        state_noise: tf.Tensor,
        dt: tf.Tensor,
        previous_time: tf.Tensor,
    ) -> tf.Tensor:
        current_time = previous_time + dt
        results = self.__ode_solver.solve(
            ode_fn=lambda t, y: self._lorenz_96_ode(t, y),
            initial_time=previous_time,
            initial_state=previous_state,
            solution_times=[current_time],
        )
        results_state = tf.reshape(results.states, previous_state.shape)
        current_state = results_state + state_noise
        return current_state

    def apply_observation_model(
        self,
        current_state: tf.Tensor,
        observation_noise: tf.Tensor,
        dt: tf.Tensor,
    ) -> tf.Tensor:
        return self.parameters.observation_function(current_state) + observation_noise

    @property
    def state_dim(self) -> int:
        return self.parameters.dim

    @property
    def observation_dim(self) -> int:
        return self.parameters.dim

    def log_of_conditional_pdf_of_observation_given_state(
        self,
        current_state_before_resampling: tf.Tensor,
        current_observation: tf.Tensor,
        dt: float,
    ) -> tf.Tensor:
        return self.parameters.log_of_conditional_pdf_of_observation_given_state(
            current_state_before_resampling, current_observation, dt
        )
