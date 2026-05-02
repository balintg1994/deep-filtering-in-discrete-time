from __future__ import annotations

import logging
from typing import Callable

import tensorflow as tf
from tensorflow.keras.optimizers.schedules import LearningRateSchedule

from src.filters.neural_network_filters.base_neural_network_filter import (
    BaseNeuralNetworkFilter,
)
from src.filters.neural_network_filters.tcn_tf_implementation import (
    TemporalConvolutionalNetwork,
)
from src.models.quantile_level import QuantileLevel


class TCNFilter(BaseNeuralNetworkFilter):
    def __init__(
        self,
        input_dimension: int,
        output_dimension: int,
        time_grid: tf.Tensor,
        quantile_levels: list[QuantileLevel],
        n_outputs_per_tcn_block: list[int],
        kernel_size: int,
        dropout_rate: float,
        n_neurons_per_readout_layer_excluding_last: list[int],
        learning_rate: float | LearningRateSchedule,
        loss_function: Callable[[tf.Tensor, tf.Tensor], tf.Tensor],
    ):
        super().__init__(
            time_grid=time_grid,
            quantile_levels=quantile_levels,
            learning_rate=learning_rate,
            loss_function=loss_function,
        )
        self.input_dimension = input_dimension
        self.output_dimension = output_dimension
        self.n_outputs_per_tcn_block = n_outputs_per_tcn_block
        self.n_neurons_per_readout_layer_excluding_last = (
            n_neurons_per_readout_layer_excluding_last
        )
        self.kernel_size = kernel_size
        self.dropout_rate = dropout_rate

    def build_model(self):
        logging.info("Building the TCN Filter's tf.keras model.")

        self.temporal_conv_net = TemporalConvolutionalNetwork(
            n_outputs_per_tcn_block=self.n_outputs_per_tcn_block,
            kernel_size=self.kernel_size,
            dropout_rate=self.dropout_rate,
        )

        inputs = tf.keras.Input(shape=(self.n_time_steps, self.input_dimension))
        normalized_inputs = tf.keras.layers.BatchNormalization(axis=-1)(inputs)
        outputs = self.temporal_conv_net(normalized_inputs)
        outputs = self._unique_forward_readout_network_applied_at_each_time_step(
            outputs
        )
        n_time_steps_after_removing_receptive_field_minus_1 = outputs.shape[1]
        outputs = tf.reshape(
            outputs,
            [
                -1,
                n_time_steps_after_removing_receptive_field_minus_1,
                self.output_dimension,
                self.n_statistics_to_learn,
            ],
        )

        self.model = tf.keras.Model(inputs, outputs)
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss=self.loss_function,
        )

        logging.info("TCN Filter's tf.keras model built successfully.")

    def _unique_forward_readout_network_applied_at_each_time_step(
        self, outputs: tf.Tensor
    ) -> tf.Tensor:
        for n_neurons in self.n_neurons_per_readout_layer_excluding_last:
            outputs = tf.keras.layers.TimeDistributed(
                tf.keras.layers.Dense(n_neurons, activation="relu")
            )(outputs)
        outputs = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Dense(
                self.output_dimension * self.n_statistics_to_learn, activation="linear"
            )
        )(outputs)
        return outputs
