from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Generator

import tensorflow as tf
import tensorflow_probability as tfp

from src.models.data_set import DataSet


class HiddenMarkovModel(ABC):
    initial_state_distribution: tfp.distributions.Distribution
    noise_distribution: (
        tfp.distributions.Distribution
    )  # state and observation noise stacked together

    @abstractmethod
    def apply_state_transition(
        self,
        previous_state: tf.Tensor,
        state_noise: tf.Tensor,
        dt: tf.Tensor,
        previous_time: tf.Tensor,
    ) -> tf.Tensor:
        pass

    @abstractmethod
    def apply_observation_model(
        self,
        current_state: tf.Tensor,
        observation_noise: tf.Tensor,
        dt: tf.Tensor,
    ) -> tf.Tensor:
        pass

    @property
    @abstractmethod
    def observation_dim(self) -> int:
        pass

    @property
    @abstractmethod
    def state_dim(self) -> int:
        pass

    @abstractmethod
    def log_of_conditional_pdf_of_observation_given_state(
        self,
        current_state_before_resampling: tf.Tensor,
        current_observation: tf.Tensor,
        dt: float,
    ) -> tf.Tensor:
        """
        Defines the logarithm of the gamma function appearing in the Definition 1.9
        of the lecture notes "Hidden Markov Models" by Prof. Ramon van Handel:
        @article{van2008hidden,
          title={Hidden markov models},
          author={van Handel, Ramon},
          journal={Unpublished lecture notes},
          year={2008}
        }
        """
        pass

    def generate_monte_carlo_samples(
        self,
        n_samples: int,
        time_grid: tf.Tensor,
    ) -> DataSet:
        logging.info(
            f"Generating Monte Carlo samples for Hidden Markov Model. \n Number of Monte Carlo samples: {n_samples}. \n Number of time steps: {len(time_grid)}. "  # noqa: E501
        )
        states = []
        observations = []
        for k, current_time in enumerate(time_grid):
            if k == 0:
                dt = tf.cast(
                    time_grid[1] - time_grid[0], dtype=tf.keras.backend.floatx()
                )  # this assumes uniform time grid
                initial_state = tf.reshape(
                    self.initial_state_distribution.sample(
                        n_samples,
                    ),
                    [n_samples, self.state_dim],
                )
                noise = self.noise_distribution.sample(
                    n_samples,
                )  # Shape: (n_samples, noise_dim)
                observation_noise = tf.reshape(
                    noise[:, self.state_dim :], [n_samples, self.observation_dim]
                )
                initial_observation = self.apply_observation_model(
                    current_state=initial_state,
                    observation_noise=observation_noise,
                    dt=dt,
                )

                states.append(initial_state)
                observations.append(initial_observation)
            else:
                previous_state = states[k - 1]
                previous_time = time_grid[k - 1]
                dt = tf.cast(
                    current_time - previous_time, dtype=tf.keras.backend.floatx()
                )

                noise = self.noise_distribution.sample(
                    n_samples,
                )  # Shape: (n_samples, noise_dim)
                state_noise = tf.reshape(
                    noise[:, : self.state_dim], [n_samples, self.state_dim]
                )
                observation_noise = tf.reshape(
                    noise[:, self.state_dim :], [n_samples, self.observation_dim]
                )

                current_state = self.apply_state_transition(
                    previous_state=previous_state,
                    state_noise=state_noise,
                    dt=dt,
                    previous_time=previous_time,
                )
                observation = self.apply_observation_model(
                    current_state=current_state,
                    observation_noise=observation_noise,
                    dt=dt,
                )

                states.append(current_state)
                observations.append(observation)

        states_tensor = self._stack_along_time_axis(states)
        observations_tensor = self._stack_along_time_axis(observations)

        logging.info("Monte Carlo samples generated.")
        return DataSet(
            time_grid=time_grid, states=states_tensor, observations=observations_tensor
        )

    @staticmethod
    def _stack_along_time_axis(data: list[tf.Tensor]) -> tf.Tensor:
        return tf.stack(
            data,
            axis=1,
        )

    def generate_batch_of_training_data(
        self,
        batch_size: int,
        time_grid: tf.Tensor,
    ) -> Generator[tuple[tf.Tensor, tf.Tensor]]:
        while True:
            training_data_batch = self.generate_monte_carlo_samples(
                n_samples=batch_size,
                time_grid=time_grid,
            )
            yield training_data_batch.observations, training_data_batch.states
