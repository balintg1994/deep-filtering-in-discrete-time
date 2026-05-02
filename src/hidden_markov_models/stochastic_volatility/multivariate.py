from __future__ import annotations

from dataclasses import dataclass

import tensorflow as tf
import tensorflow_probability as tfp

from src.examples.multivariate_stochastic_volatility.matrix_projection_computer import (
    MatrixProjectionComputer,
)
from src.hidden_markov_models.custom_noise_distribution import CustomNoiseDistribution
from src.hidden_markov_models.interface import HiddenMarkovModel

ABS_TOLERANCE_FOR_SYMMETRICITY = 1e-6
MINIMUM_EXPECTED_EIGENVALUE = 1e-6
IDENTITY_REGULARISATION_FACTOR = 1e-6


@dataclass
class MultivariateWishartParameters:
    M: tf.Tensor  # d x d matrix for drift
    Q: tf.Tensor  # d x d matrix for diffusion
    rho: tf.Tensor  # Correlation vector for Brownian motions (length d)
    risk_free_rate: tf.Tensor
    initial_cov_matrix: (
        tf.Tensor
    )  # Initial covariance matrix (d x d, positive definite)
    beta: tf.Tensor  # Gindikin coefficient (> d-1)

    _DTYPE = tf.keras.backend.floatx()

    def __post_init__(self):
        self.L = tf.linalg.cholesky(self.beta * (tf.transpose(self.Q) @ self.Q))

        if self.dimension != tf.shape(self.L)[1]:
            raise ValueError("Matrix L must be square.")
        if (
            self.dimension != tf.shape(self.M)[0]
            or self.dimension != tf.shape(self.Q)[0]
        ):
            raise ValueError("Matrices L, M, and Q must have the same dimensions.")
        if self.dimension != tf.size(self.rho):
            raise ValueError(
                "Matrix L and vector rho must have the compatible dimensions."
            )
        if (
            self.dimension != tf.shape(self.initial_cov_matrix)[0]
            or self.dimension != tf.shape(self.initial_cov_matrix)[1]
        ):
            raise ValueError(
                "The initial covariance matrix must be a square matrix of the same dimensions as the matrix L."  # noqa: E501
            )
        if self.beta <= tf.cast(self.dimension - 1, dtype=tf.keras.backend.floatx()):
            raise ValueError("Beta must be greater than d-1.")

        if tf.reduce_sum(tf.math.square(self.rho)) > 1:
            raise ValueError(
                "The L2 norm of the vector 'rho' must be upper bounded by 1. "
            )

    @property
    def dimension(self) -> int:
        return self.L.shape[0]

    @classmethod
    def generate_random_parameters(
        cls, dimension: int
    ) -> MultivariateWishartParameters:
        assymptotic_cov_matrix = cls._generate_random_positive_definite_matrix(
            dimension=dimension,
            desired_scale_for_mean_of_diagonals=0.04,
        )
        M = -cls._generate_random_positive_definite_matrix(
            dimension=dimension,
            desired_scale_for_mean_of_diagonals=3.0,
        )
        correlation_vector = cls._generate_random_correlation_vector(dimension)
        beta = cls._generate_random_gindikin_coefficient(dimension)

        Q = cls._generate_random_diffusion_matrix(
            mean_reversion_matrix=M,
            assymptotic_cov_matrix=assymptotic_cov_matrix,
            gindikin_coefficient=beta,
        )

        return cls(
            M=tf.constant(M, dtype=cls._DTYPE),
            Q=tf.constant(Q, dtype=cls._DTYPE),
            rho=tf.constant(correlation_vector, dtype=cls._DTYPE),
            risk_free_rate=tf.constant(0.1, dtype=cls._DTYPE),
            initial_cov_matrix=tf.cast(
                tf.identity(assymptotic_cov_matrix), dtype=cls._DTYPE
            ),
            beta=tf.constant(beta, dtype=cls._DTYPE),
        )

    @classmethod
    def _generate_random_diffusion_matrix(
        cls,
        mean_reversion_matrix: tf.Tensor,
        assymptotic_cov_matrix: tf.Tensor,
        gindikin_coefficient: tf.Tensor,
    ) -> tf.Tensor:
        mean_reversion_matrix = tf.cast(mean_reversion_matrix, dtype=cls._DTYPE)
        assymptotic_cov_matrix = tf.cast(assymptotic_cov_matrix, dtype=cls._DTYPE)
        gindikin_coefficient = tf.cast(gindikin_coefficient, dtype=cls._DTYPE)

        scaling_factor = -tf.cast(1.0, dtype=cls._DTYPE) / gindikin_coefficient
        QTQ = scaling_factor * (
            mean_reversion_matrix @ assymptotic_cov_matrix
            + assymptotic_cov_matrix @ tf.transpose(mean_reversion_matrix)
        )
        old_shape = QTQ.shape
        QTQ = tf.reshape(QTQ, (1, *old_shape))
        QTQ = MatrixProjectionComputer.compute(
            matrix=QTQ,
            abs_tolerance_for_symmetricity=ABS_TOLERANCE_FOR_SYMMETRICITY,
            minimum_expected_eigenvalue=MINIMUM_EXPECTED_EIGENVALUE,
            identity_regularisation_factor=IDENTITY_REGULARISATION_FACTOR,
        )
        cholesky_factor = tf.linalg.cholesky(QTQ)
        return tf.cast(tf.reshape(cholesky_factor, old_shape), dtype=cls._DTYPE)

    @classmethod
    def _generate_random_positive_definite_matrix(
        cls,
        dimension: int,
        desired_scale_for_mean_of_diagonals: float,
    ) -> tf.Tensor:
        radius = tf.sqrt(3 * desired_scale_for_mean_of_diagonals / dimension)
        centered_uniform_distribution = tfp.distributions.Uniform(
            low=-tf.cast(radius, dtype=cls._DTYPE),
            high=tf.cast(radius, dtype=cls._DTYPE),
        )
        random_matrix = centered_uniform_distribution.sample(
            sample_shape=(dimension, dimension)
        )
        return tf.matmul(random_matrix, random_matrix, transpose_b=True)

    @classmethod
    def _generate_random_gindikin_coefficient(cls, dimension: int) -> tf.Tensor:
        uniform_distribution = tfp.distributions.Uniform(
            low=tf.cast(dimension - 1 + 1e-6, dtype=cls._DTYPE),
            high=tf.cast(dimension**2, dtype=cls._DTYPE),
        )
        return uniform_distribution.sample(1)

    @classmethod
    def _generate_random_correlation_vector(cls, dimension: int) -> tf.Tensor:
        uniform_distribution = tfp.distributions.Uniform(
            low=tf.constant(-1.0, dtype=cls._DTYPE),
            high=tf.constant(1.0, dtype=cls._DTYPE),
        )
        while True:
            rho = uniform_distribution.sample(sample_shape=(dimension,))
            if tf.reduce_sum(tf.math.square(rho)) <= 1:
                break
        return rho


class MultivariateWishartModel(HiddenMarkovModel):
    def __init__(self, parameters: MultivariateWishartParameters) -> None:
        self.parameters = parameters
        self.initial_state_distribution = tfp.distributions.Deterministic(
            loc=tf.constant(
                self.parameters.initial_cov_matrix, dtype=tf.keras.backend.floatx()
            )
        )
        self.noise_distribution = CorrelatedBrownianMotionIncrements(
            dimension=self.parameters.dimension,
            vector_of_correlations=self.parameters.rho,
        )

        self._DTYPE = tf.keras.backend.floatx()

    def apply_state_transition(
        self,
        previous_state: tf.Tensor,
        state_noise: tf.Tensor,
        dt: tf.Tensor,
        previous_time: tf.Tensor,
    ) -> tf.Tensor:
        previous_state = self._as_square_matrix(previous_state)
        state_noise = self._as_square_matrix(state_noise)

        drift = self._compute_drift_for_state_transition(
            previous_state=previous_state, dt=dt
        )
        diffusion = self._compute_diffusion_for_state_transition(
            previous_state=previous_state,
            state_noise=state_noise,
            dt=dt,
        )
        current_state = previous_state + drift + diffusion  # Shape: (n_samples, d, d)
        current_state = MatrixProjectionComputer.compute(
            matrix=current_state,
            abs_tolerance_for_symmetricity=ABS_TOLERANCE_FOR_SYMMETRICITY,
            minimum_expected_eigenvalue=MINIMUM_EXPECTED_EIGENVALUE,
            identity_regularisation_factor=IDENTITY_REGULARISATION_FACTOR,
        )
        return self._as_flat_vector(current_state)

    def _compute_drift_for_state_transition(
        self,
        previous_state: tf.Tensor,
        dt: tf.Tensor,
    ) -> tf.Tensor:
        LL_T = tf.matmul(
            self.parameters.L, tf.transpose(self.parameters.L)
        )  # Shape: (d, d)
        MSigma = tf.matmul(
            self.parameters.M, previous_state
        )  # Shape: (n_samples, d, d)
        # Shape: (n_samples, d, d)
        SigmaM_T = tf.matmul(previous_state, tf.transpose(self.parameters.M))
        drift = (LL_T + MSigma + SigmaM_T) * dt  # Shape: (n_samples, d, d)
        return drift

    def _compute_diffusion_for_state_transition(
        self,
        previous_state: tf.Tensor,
        state_noise: tf.Tensor,
        dt: tf.Tensor,
    ) -> tf.Tensor:
        sqrt_Sigma = tf.linalg.cholesky(previous_state)
        term_1 = tf.matmul(sqrt_Sigma, state_noise)
        term_1 = tf.matmul(term_1, self.parameters.Q)
        term_2 = tf.matmul(
            tf.transpose(self.parameters.Q),
            tf.transpose(state_noise, perm=[0, 2, 1]),
        )
        term_2 = tf.matmul(term_2, sqrt_Sigma)
        diffusion = tf.sqrt(dt) * (term_1 + term_2)
        return diffusion  # Shape: (n_samples, d, d)

    def apply_observation_model(
        self,
        current_state: tf.Tensor,
        observation_noise: tf.Tensor,
        dt: tf.Tensor,
    ) -> tf.Tensor:
        current_state = self._as_square_matrix(current_state)

        drift = self._compute_drift_for_observation_model(
            current_state=current_state, dt=dt
        )
        diffusion = self._compute_diffusion_for_observation_model(
            current_state=current_state,
            observation_noise=observation_noise,
            dt=dt,
        )
        return drift + diffusion

    def _compute_drift_for_observation_model(
        self, current_state: tf.Tensor, dt: tf.Tensor
    ) -> tf.Tensor:
        n_samples = current_state.shape[0]
        vector_of_risk_free_rate = self.parameters.risk_free_rate * tf.ones(
            [n_samples, self.parameters.dimension], dtype=self._DTYPE
        )
        drift = (
            vector_of_risk_free_rate
            - tf.cast(0.5, dtype=self._DTYPE) * tf.linalg.diag_part(current_state)
        ) * dt  # shape: (n_samples, d)
        return drift

    @staticmethod
    def _compute_diffusion_for_observation_model(
        current_state: tf.Tensor,
        observation_noise: tf.Tensor,
        dt: tf.Tensor,
    ) -> tf.Tensor:
        sqrt_Sigma = tf.linalg.cholesky(current_state)  # Shape: (n_samples, d, d)
        diffusion = tf.linalg.matvec(sqrt_Sigma, observation_noise)
        return tf.sqrt(dt) * diffusion

    def log_of_conditional_pdf_of_observation_given_state(
        self,
        current_state_before_resampling: tf.Tensor,
        current_observation: tf.Tensor,
        dt: float,
    ) -> tf.Tensor:
        raise NotImplementedError(
            "Gamma function not yet implemented for MultivariateWishartModel."
        )

    @property
    def state_dim(self) -> int:
        return self.parameters.dimension**2

    @property
    def observation_dim(self) -> int:
        return self.parameters.dimension

    def _as_square_matrix(
        self,
        flat_matrix: tf.Tensor,
    ) -> tf.Tensor:
        return tf.reshape(
            flat_matrix, [-1, self.parameters.dimension, self.parameters.dimension]
        )

    def _as_flat_vector(
        self,
        square_matrix: tf.Tensor,
    ) -> tf.Tensor:
        return tf.reshape(square_matrix, [-1, self.parameters.dimension**2])


class CorrelatedBrownianMotionIncrements(CustomNoiseDistribution):
    def __init__(
        self,
        dimension: int,
        vector_of_correlations: tf.Tensor,
    ) -> None:
        self._dtype = tf.keras.backend.floatx()

        self.dimension = dimension
        self.vector_of_correlations = tf.cast(vector_of_correlations, dtype=self._dtype)
        self.l2_norm_squared_of_correlations = tf.reduce_sum(
            tf.math.square(self.vector_of_correlations)
        )
        self.W_dist = tfp.distributions.MultivariateNormalDiag(
            loc=tf.zeros([self.dimension * self.dimension], dtype=self._dtype),
            scale_diag=tf.ones([self.dimension * self.dimension], dtype=self._dtype),
        )
        self.B_dist = tfp.distributions.MultivariateNormalDiag(
            loc=tf.zeros([self.dimension], dtype=self._dtype),
            scale_diag=tf.ones([self.dimension], dtype=self._dtype),
        )

    def sample(self, n_samples: int) -> tf.Tensor:
        W_flat = self.W_dist.sample(n_samples)  # (n_samples, d*d)
        B = self.B_dist.sample(n_samples)  # (n_samples, d)

        W = tf.reshape(W_flat, [n_samples, self.dimension, self.dimension])
        term_1 = (
            tf.sqrt(
                tf.cast(1.0, dtype=self._dtype) - self.l2_norm_squared_of_correlations
            )
            * B
        )
        rho = tf.reshape(self.vector_of_correlations, [self.dimension, 1])
        rho = tf.tile(tf.expand_dims(rho, axis=0), multiples=[n_samples, 1, 1])
        term_2 = W @ rho
        term_2 = tf.reshape(term_2, [n_samples, self.dimension])
        Z = term_1 + term_2  # (n_samples, d)

        return tf.concat([W_flat, Z], axis=1)  # Shape: (n_samples, d*d + d)
