import logging
import time
from abc import ABC
from typing import Callable

import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers.schedules import LearningRateSchedule

from src.constants import INDEX_VALUE_FOR_CONDITIONAL_MEAN
from src.filters.base_filter import BaseFilter, FitMetaData, PredictionMetaData
from src.models.data_set import DataSet
from src.models.filtering_prediction import FilteringPrediction
from src.models.quantile_level import QuantileLevel


class BaseNeuralNetworkFilter(BaseFilter, ABC):
    def __init__(
        self,
        time_grid: tf.Tensor,
        quantile_levels: list[QuantileLevel],
        learning_rate: float | LearningRateSchedule,
        loss_function: Callable[[tf.Tensor, tf.Tensor], tf.Tensor],
    ) -> None:
        super().__init__(
            time_grid=time_grid,
            quantile_levels=quantile_levels,
        )
        self.learning_rate = learning_rate
        self.loss_function = loss_function
        self.n_statistics_to_learn = (
            len(self.quantile_levels) + 1
        )  # +1 for the conditional mean

    def fit(
        self,
        dataset: DataSet | tf.data.Dataset,
        n_train_samples: int | None = None,
        batch_size: int | None = None,
        **kwargs,
    ) -> None:
        if not batch_size:
            msg = (
                "Any instance of 'BaseNeuralNetworkFilter' requires the argument \n"
                "'batch_size' to be specified in the 'fit' method. "
            )
            raise ValueError(msg)

        if not n_train_samples:
            msg = (
                "Any instance of 'BaseNeuralNetworkFilter' requires the argument \n"
                "'n_train_samples' to be specified in the 'fit' method. "
            )
            raise ValueError(msg)

        self._create_input_normalisation(dataset, batch_size)
        self._create_output_normalisation(dataset, batch_size)

        self.build_model()

        logging.info("Starting to fit the Neural Network Filter.")
        start_time = time.time()
        if isinstance(dataset, DataSet):
            inputs = self.inputs_normaliser(dataset.observations)
            outputs = self.outputs_normaliser(dataset.states)
            self.model.fit(
                x=inputs,
                y=outputs,
                batch_size=batch_size,
                **kwargs,
            )
        elif isinstance(dataset, tf.data.Dataset):
            normalised_dataset = dataset.map(
                lambda obs, states: (
                    self.inputs_normaliser(obs),
                    self.outputs_normaliser(states),
                )
            )
            steps_per_epoch = n_train_samples // batch_size
            self.model.fit(
                normalised_dataset, steps_per_epoch=steps_per_epoch, **kwargs
            )
        else:
            raise ValueError("Dataset must be of type 'DataSet' or 'tf.data.DataSet'. ")
        end_time = time.time()

        self._latest_fit_metadata = FitMetaData(
            estimator_name=type(self).__name__,
            elapsed_seconds=end_time - start_time,
            executed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

        logging.info("Neural Network Filter fitted.")

    def _create_input_normalisation(
        self,
        dataset: DataSet | tf.data.Dataset,
        batch_size: int,
    ) -> None:
        self.inputs_normaliser = tf.keras.layers.Normalization(axis=-1)
        if isinstance(dataset, DataSet):
            obs_for_normalisation = dataset.observations[:batch_size, :, :]
        elif isinstance(dataset, tf.data.Dataset):
            obs_for_normalisation = dataset.map(lambda obs, states: obs).take(1)
        else:
            raise ValueError("Dataset must be of type 'DataSet' or 'tf.data.DataSet'. ")

        self.inputs_normaliser.adapt(obs_for_normalisation)

    def _create_output_normalisation(
        self,
        dataset: DataSet | tf.data.Dataset,
        batch_size: int,
    ) -> None:
        self.outputs_normaliser = tf.keras.layers.Normalization(axis=-1)
        if isinstance(dataset, DataSet):
            states_for_normalisation = dataset.states[:batch_size, :, :]
        elif isinstance(dataset, tf.data.Dataset):
            states_for_normalisation = dataset.map(lambda obs, states: states).take(1)
        else:
            raise ValueError("Dataset must be of type 'DataSet' or 'tf.data.DataSet'. ")

        self.outputs_normaliser.adapt(states_for_normalisation)

    def predict(self, observations: tf.Tensor, **kwargs) -> FilteringPrediction:
        logging.info("Starting to make predictions with the Neural Network Filter.")
        start_time = time.time()
        inputs = self.inputs_normaliser(observations)
        predictions = self.model.predict(
            x=inputs,
            **kwargs,
        )  # shape: [n_samples, n_time_steps, state_dim, (1 + n_quantiles_to_learn)]
        predictions = self._denormalise_outputs(predictions)
        end_time = time.time()
        cond_mean_predictions = predictions[:, :, :, INDEX_VALUE_FOR_CONDITIONAL_MEAN]
        cond_quantiles_predictions = {
            ql: predictions[:, :, :, INDEX_VALUE_FOR_CONDITIONAL_MEAN + i + 1]
            for i, ql in enumerate(self.quantile_levels)
        }
        predictions = FilteringPrediction.from_arrays(
            conditional_mean=cond_mean_predictions,
            conditional_quantiles=cond_quantiles_predictions,
        )
        self._latest_prediction_metadata = PredictionMetaData(
            estimator_name=type(self).__name__,
            elapsed_seconds=end_time - start_time,
            executed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        logging.info("Neural Network Filter Predictions completed. ")
        return predictions

    def _denormalise_outputs(self, predictions: np.ndarray) -> np.ndarray:
        output_mean = tf.expand_dims(self.outputs_normaliser.mean, axis=-1).numpy()
        output_std = tf.expand_dims(
            tf.sqrt(self.outputs_normaliser.variance), axis=-1
        ).numpy()
        return output_mean + predictions * output_std
