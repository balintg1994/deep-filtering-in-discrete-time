from __future__ import annotations

import tensorflow as tf
import tensorflow_probability as tfp

from src.hidden_markov_models.custom_noise_distribution import CustomNoiseDistribution


class DeterministicVectorWithRandomComponentCorruptedWithGaussianNoise(
    CustomNoiseDistribution
):
    def __init__(
        self,
        dimension: int,
        constant_base_value_for_vector: float,
    ) -> None:
        self.dimension = dimension
        self.constant_base_value_for_vector = constant_base_value_for_vector
        self._dtype = tf.keras.backend.floatx()

    def sample(self, n_samples: int) -> tf.Tensor:
        base_vector = tfp.distributions.Deterministic(
            loc=tf.constant(
                [self.constant_base_value_for_vector] * self.dimension,
                dtype=self._dtype,
            )
        ).sample(sample_shape=(n_samples,))
        idx = tf.random.uniform(
            shape=(n_samples,), minval=0, maxval=self.dimension, dtype=tf.int32
        )
        gaussian_noise = tfp.distributions.Normal(
            loc=tf.constant(0.0, dtype=self._dtype),
            scale=tf.constant(0.05, dtype=self._dtype),
        ).sample((n_samples,))

        sample_ids = tf.range(n_samples, dtype=tf.int32)
        indices = tf.stack([sample_ids, idx], axis=1)
        corrupted_vector = tf.tensor_scatter_nd_add(
            base_vector, indices, gaussian_noise
        )
        return corrupted_vector


class NoStateNoiseMultivariateGaussianObservationNoise(CustomNoiseDistribution):
    def __init__(
        self,
        state_dim: int,
        obs_dim: int,
        gaussian_mean: tf.Tensor,
        gaussian_cov: tf.Tensor,
    ) -> None:
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        assert gaussian_mean.shape[0] == obs_dim
        assert gaussian_cov.shape[0] == gaussian_cov.shape[1]
        assert gaussian_cov.shape[0] == obs_dim
        self._dtype = tf.keras.backend.floatx()
        gaussian_mean = tf.cast(gaussian_mean, dtype=self._dtype)
        gaussian_cov = tf.cast(gaussian_cov, dtype=self._dtype)

        self.observation_noise_distribution = (
            tfp.distributions.MultivariateNormalFullCovariance(
                loc=gaussian_mean,
                covariance_matrix=gaussian_cov,
            )
        )

    def sample(self, n_samples: int) -> tf.Tensor:
        state_noise = tf.zeros((n_samples, self.state_dim), dtype=self._dtype)
        obs_noise = self.observation_noise_distribution.sample(n_samples)
        return tf.concat([state_noise, obs_noise], axis=-1)


class NoStateNoiseMultivariateStudentObservationNoise(CustomNoiseDistribution):
    def __init__(
        self,
        state_dim: int,
        obs_dim: int,
        degree_of_freedom: int,
        loc_vector: tf.Tensor,
        scale_matrix: tf.Tensor,
    ) -> None:
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        assert loc_vector.shape[0] == obs_dim
        assert scale_matrix.shape[0] == scale_matrix.shape[1]
        assert scale_matrix.shape[0] == obs_dim
        self._dtype = tf.keras.backend.floatx()
        loc_vector = tf.cast(loc_vector, dtype=self._dtype)
        scale_matrix = tf.cast(scale_matrix, dtype=self._dtype)

        scale_op = tf.linalg.LinearOperatorLowerTriangular(scale_matrix)

        self.observation_noise_distribution = (
            tfp.distributions.MultivariateStudentTLinearOperator(
                df=degree_of_freedom,
                loc=loc_vector,
                scale=scale_op,
            )
        )

    def sample(self, n_samples: int) -> tf.Tensor:
        state_noise = tf.zeros((n_samples, self.state_dim), dtype=self._dtype)
        obs_noise = self.observation_noise_distribution.sample(n_samples)
        return tf.concat([state_noise, obs_noise], axis=-1)
