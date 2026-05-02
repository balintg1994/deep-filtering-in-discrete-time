import logging

import tensorflow as tf

from src.models.custom_errors import ShapeMismatchError

logger = logging.getLogger(__name__)


class MatrixProjectionComputer:
    @classmethod
    def compute(
        cls,
        matrix: tf.Tensor,
        abs_tolerance_for_symmetricity: float,
        minimum_expected_eigenvalue: float,
        identity_regularisation_factor: float,
    ) -> tf.Tensor:
        if minimum_expected_eigenvalue < 0:
            raise ValueError(
                "The minimum expected eigenvalue must be greater or equal to zero. "
            )
        cls._ensure_expected_shape(matrix)
        tf.debugging.assert_all_finite(matrix, "Matrix contains NaNs or Infs")
        matrix = cls._project_on_the_cone_of_symmetric_matrices(
            matrix=matrix,
            abs_tolerance=abs_tolerance_for_symmetricity,
        )
        matrix = cls._project_on_the_cone_of_positive_semidefinite_matrices(
            matrix=matrix,
            minimum_expected_eigenvalue=minimum_expected_eigenvalue,
            identity_regularisation_factor=identity_regularisation_factor,
        )
        return matrix

    @staticmethod
    def _ensure_expected_shape(matrix: tf.Tensor) -> None:
        if not len(matrix.shape) == 3:
            msg = f"'MatrixProjectionComputer' expects an input matrix of shape [n_samples, dimension, dimension]. Received tensor of shape {matrix.shape}. "  # noqa: E501
            raise ShapeMismatchError(msg)

    @staticmethod
    def _project_on_the_cone_of_symmetric_matrices(
        matrix: tf.Tensor,
        abs_tolerance: float = 1e-6,
    ) -> tf.Tensor:
        matrix_T = tf.transpose(matrix, perm=[0, 2, 1])
        is_symmetric = tf.reduce_all(
            tf.abs(matrix - matrix_T) < abs_tolerance,
            axis=[1, 2],
        )
        if not tf.reduce_all(is_symmetric):
            msg = "For some Monte Carlo samples, the received matrices are not symmetric. Replacing those instances of M by (M + M.T) / 2."  # noqa: E501
            logger.info(msg)
        symmetrised_matrix = (matrix + matrix_T) / 2.0
        mask = tf.broadcast_to(is_symmetric[:, None, None], tf.shape(matrix))
        matrix = tf.where(mask, matrix, symmetrised_matrix)
        return matrix

    @staticmethod
    def _project_on_the_cone_of_positive_semidefinite_matrices(
        matrix: tf.Tensor,
        minimum_expected_eigenvalue: float = 1e-6,
        identity_regularisation_factor: float = 1e-6,
    ) -> tf.Tensor:
        if minimum_expected_eigenvalue < 0:
            raise ValueError(
                "The expected minimum eigenvalue must be greater or equal to zero. "
            )
        eigvals, eigvecs = tf.linalg.eigh(
            matrix,
        )  # eigvals: (n_samples, d), eigvecs: (n_samples, d, d)
        min_eigen_values = tf.reduce_min(eigvals, axis=1)
        is_positive_semidefinite = min_eigen_values >= minimum_expected_eigenvalue
        is_positive_semidefinite = tf.reshape(is_positive_semidefinite, [-1, 1, 1])
        if not tf.reduce_all(is_positive_semidefinite):
            msg = f"For some Monte Carlo samples, the state provided matrices are is not positive semidefinite. Replacing those instances of Sigma by OLO.T + {identity_regularisation_factor} * Id, where O is the matrix of eigenvectors and L is the perturbed matrix of eigenvalues, where each eigenvalue < {minimum_expected_eigenvalue} has been set to {minimum_expected_eigenvalue}. "  # noqa: E501
            logging.info(msg)
        eigvals = tf.maximum(eigvals, minimum_expected_eigenvalue)
        regularised_state_matrix = tf.matmul(
            eigvecs,
            tf.matmul(tf.linalg.diag(eigvals), tf.transpose(eigvecs, perm=[0, 2, 1])),
        )
        regularised_state_matrix += identity_regularisation_factor * tf.eye(
            matrix.shape[-1], dtype=matrix.dtype
        )
        matrix = tf.where(is_positive_semidefinite, matrix, regularised_state_matrix)
        return matrix
