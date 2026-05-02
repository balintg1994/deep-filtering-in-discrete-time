import tensorflow as tf

from src.constants import INDEX_VALUE_FOR_CONDITIONAL_MEAN
from src.models.custom_errors import ShapeMismatchError
from src.models.quantile_level import QuantileLevel


class CombinedFilteringLoss:
    LOSS_FUNCTION_SCOPE_NAME = "loss_function"

    def __init__(
        self,
        quantile_levels_to_learn: list[QuantileLevel],
    ):
        self.quantile_levels_to_learn = quantile_levels_to_learn

    def __call__(self, targets: tf.Tensor, predictions: tf.Tensor):
        input_time_steps = targets.shape[1]
        output_time_steps = predictions.shape[1]
        assert input_time_steps >= output_time_steps
        targets = targets[:, -output_time_steps:, :]
        with tf.name_scope(self.LOSS_FUNCTION_SCOPE_NAME):
            total_loss = 0.0
            total_loss += self._compute_mse_loss(
                predictions=predictions,
                targets=targets,
            )
            total_loss += self._compute_sum_of_quantile_losses(
                predictions=predictions,
                targets=targets,
            )
        return total_loss

    def _compute_mse_loss(self, targets: tf.Tensor, predictions: tf.Tensor):
        predictions_for_conditional_mean = predictions[
            :, :, :, INDEX_VALUE_FOR_CONDITIONAL_MEAN
        ]
        self._ensure_dimensions_are_aligned(
            shape_left=predictions_for_conditional_mean.shape,
            shape_right=targets.shape,
        )
        mse = tf.reduce_mean(
            tf.square(predictions_for_conditional_mean - targets), axis=None
        )
        return mse

    def _compute_sum_of_quantile_losses(
        self,
        targets: tf.Tensor,
        predictions: tf.Tensor,
    ):
        loss = 0.0
        for i, quantile_level in enumerate(self.quantile_levels_to_learn):
            loss += self._compute_quantile_loss_for_given_quantile_level(
                predictions=predictions,
                targets=targets,
                quantile_level=quantile_level,
                index_value=INDEX_VALUE_FOR_CONDITIONAL_MEAN + i + 1,
            )
        return loss

    def _compute_quantile_loss_for_given_quantile_level(
        self,
        targets: tf.Tensor,
        predictions: tf.Tensor,
        quantile_level: QuantileLevel,
        index_value: int,
    ):
        predictions_for_conditional_quantile_at_given_level = predictions[
            :, :, :, index_value
        ]
        self._ensure_dimensions_are_aligned(
            shape_left=predictions_for_conditional_quantile_at_given_level.shape,
            shape_right=targets.shape,
        )
        quantile_loss = self._pinball_function(
            targets - predictions_for_conditional_quantile_at_given_level,
            quantile_level=quantile_level,
        )
        quantile_loss = tf.reduce_mean(quantile_loss, axis=None)
        return quantile_loss

    @staticmethod
    def _pinball_function(x: tf.Tensor, quantile_level: QuantileLevel) -> tf.Tensor:
        indicator = tf.cast(
            x < tf.constant(0.0, dtype=tf.keras.backend.floatx()),
            dtype=tf.keras.backend.floatx(),
        )
        quantile_level = tf.constant(
            quantile_level.value, dtype=tf.keras.backend.floatx()
        )
        return (quantile_level - indicator) * x

    @staticmethod
    def _ensure_dimensions_are_aligned(shape_left, shape_right) -> None:
        if not shape_left == shape_right:
            msg = f"Shapes {shape_left} and {shape_right} are not aligned. "
            raise ShapeMismatchError(msg)
