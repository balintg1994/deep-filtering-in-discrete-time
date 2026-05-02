# The first implementation that we tested was based on
# https://github.com/ceshine/tensorflow-crash-course?source=post_page-----7f6633fcc7c7---------------------------------------
# and https://medium.com/the-artificial-impostor/notes-understanding-tensorflow-part-3-7f6633fcc7c7, which uses Layer Normalization (https://arxiv.org/abs/1607.06450)
# The current architecture was later slightly refactored (and uses, like the original Residual Block paper https://ieeexplore.ieee.org/document/7780459, Batch Normalization https://arxiv.org/abs/1502.03167) but is still inspired from the above source, as well as the original TCN paper
# @misc{bai2018empiricalevaluationgenericconvolutional,
#       title={An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling},
#       author={Bai, Shaojie and Kolter, J. Zico and Koltun, Vladlen},
#       year={2018},
#       eprint={1803.01271},
#       eprinttype = {arXiv},
#       archivePrefix={arXiv preprint},
#       primaryClass={cs.LG},
#       url={https://arxiv.org/abs/1803.01271},
# },
# which employs Weight Normalization (https://arxiv.org/abs/1602.07868).

# The above GitHub repository is subject to the below permission and copyright notice

# MIT License
#
# Copyright (c) 2018 CeShine Lee
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import logging

import tensorflow as tf

logger = logging.getLogger(__name__)


class TCNBlock(tf.keras.layers.Layer):
    def __init__(
        self,
        n_outputs: int,
        kernel_size: int,
        dilation_rate: float,
        dropout_rate: float = 0.0,
    ) -> None:
        super(TCNBlock, self).__init__()
        self.n_outputs = n_outputs
        self.conv1 = tf.keras.layers.Conv1D(
            filters=n_outputs,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding="causal",
        )
        self.norm1 = tf.keras.layers.BatchNormalization(axis=-1)
        self.dropout1 = tf.keras.layers.Dropout(
            rate=dropout_rate,
            noise_shape=[tf.constant(1), tf.constant(1), tf.constant(self.n_outputs)],
        )

        self.conv2 = tf.keras.layers.Conv1D(
            filters=n_outputs,
            kernel_size=kernel_size,
            dilation_rate=dilation_rate,
            padding="causal",
        )
        self.norm2 = tf.keras.layers.BatchNormalization(axis=-1)
        self.dropout2 = tf.keras.layers.Dropout(
            rate=dropout_rate,
            noise_shape=[tf.constant(1), tf.constant(1), tf.constant(self.n_outputs)],
        )

        self.activation = tf.keras.layers.Activation("relu")

        self.optional_1d_conv_for_residual = tf.keras.layers.Conv1D(
            filters=n_outputs,
            kernel_size=1,
        )

    def call(self, inputs: tf.Tensor, training: bool = True) -> tf.Tensor:
        x = self._first_dilated_convolutional_layer(inputs=inputs, training=training)

        residual = self._second_dilated_convolutional_layer(
            inputs=x,
            training=training,
        )

        if residual.shape[-1] != inputs.shape[-1]:
            inputs = self.optional_1d_conv_for_residual(inputs)
        else:
            inputs = inputs

        return self.activation(residual + inputs)

    def _first_dilated_convolutional_layer(
        self, inputs: tf.Tensor, training: bool = True
    ) -> tf.Tensor:
        x = self.conv1(inputs)
        x = self.activation(x)
        x = self.norm1(x)
        x = self.dropout1(x, training=training)
        return x

    def _second_dilated_convolutional_layer(
        self,
        inputs: tf.Tensor,
        training: bool = True,
    ):
        x = self.conv2(inputs)
        x = self.activation(x)
        x = self.norm2(x)
        x = self.dropout2(x, training=training)
        return x


class TemporalConvolutionalNetwork(tf.keras.layers.Layer):
    def __init__(
        self,
        n_outputs_per_tcn_block: list[int],
        kernel_size=2,
        dropout_rate=0.2,
        trainable=True,
        **kwargs,
    ):
        super(TemporalConvolutionalNetwork, self).__init__(
            trainable=trainable, **kwargs
        )
        self.kernel_size = kernel_size

        self.layers = []
        n_tcn_blocks = len(n_outputs_per_tcn_block)
        for i in range(n_tcn_blocks):
            dilation_rate = 2**i
            n_outputs = n_outputs_per_tcn_block[i]
            self.layers.append(
                TCNBlock(
                    n_outputs=n_outputs,
                    kernel_size=kernel_size,
                    dilation_rate=dilation_rate,
                    dropout_rate=dropout_rate,
                )
            )

        logger.info(
            f"Initialised Temporal Convolutional Network with receptive field size {self.receptive_field_size}. "  # noqa: E501
        )

    def __call__(self, inputs, training=True):
        outputs = inputs
        for layer in self.layers:
            outputs = layer(outputs, training=training)
        # padding = "causal" uses 0 padding on the left
        # the first 'receptive field -1' outputs are therefore based
        # on padded values and should be discarded.
        outputs = tf.keras.layers.Cropping1D((self.receptive_field_size - 1, 0))(
            outputs
        )
        return outputs

    @property
    def receptive_field_size(self):
        return self.compute_receptive_field_size(
            number_of_residual_blocks=len(self.layers),
            kernel_size=self.kernel_size,
        )

    @staticmethod
    def compute_receptive_field_size(
        number_of_residual_blocks: int,
        kernel_size: int,
    ) -> int:
        return 1 + (kernel_size - 1) * (2**number_of_residual_blocks - 1)
