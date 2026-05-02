from __future__ import annotations

import tensorflow as tf

from src.hidden_markov_models.stochastic_volatility.multivariate import (
    MultivariateWishartParameters,
)
from src.models.quantile_level import QuantileLevel

QUANTILE_LEVELS_TO_LEARN = [
    QuantileLevel(0.05),
    QuantileLevel(0.95),
]


N_TRAIN_SAMPLES = 5_000_000
N_TEST_SAMPLES = 1000

N_OUTPUTS_PER_TCN_BLOCK = [128, 64, 32]
TCN_KERNEL_SIZE = 5
TCN_N_NEURONS_PER_READOUT_LAYER_EXCLUDING_LAST = [64, 32, 16]
TCN_DROPOUT_RATE = 0.0
TCN_BATCH_SIZE = 2**13
TCN_EPOCHS = 1
TCN_INITIAL_LR = 0.02
TCN_LR_DECAY_STEPS = (N_TRAIN_SAMPLES // TCN_BATCH_SIZE) + (
    1 if N_TRAIN_SAMPLES % TCN_BATCH_SIZE == 0 else 0
)
TCN_LR_ALPHA = 1e-3 // TCN_INITIAL_LR
TCN_LR_WARMUP_TARGET = 0.05
TCN_L_WARMUP_STEPS = 10


DEFAULT_TWO_DIMENSIONAL_MODEL_PARAMETERS = MultivariateWishartParameters(
    M=tf.constant([[-2.5, -1.5], [-1.5, -2.5]], dtype=tf.keras.backend.floatx()),
    Q=tf.constant(
        [[0.21, -0.14], [0.14, 0.21]], dtype=tf.keras.backend.floatx()
    ),  # d x d matrix for diffusion
    rho=tf.constant(
        [-0.6, -0.6], dtype=tf.keras.backend.floatx()
    ),  # Correlation vector for Brownian motions (length d)
    risk_free_rate=tf.constant(
        0.0, dtype=tf.keras.backend.floatx()
    ),  # Drift term for the risky assets (length d)
    initial_cov_matrix=tf.constant(
        [[0.09, -0.036], [-0.036, 0.09]], dtype=tf.keras.backend.floatx()
    ),
    beta=tf.constant(7.14286, dtype=tf.keras.backend.floatx()),
)

N_TIME_STEPS_FOR_PREDICTION = 100
RECEPTIVE_FIELD_SIZE = 1 + (TCN_KERNEL_SIZE - 1) * (
    2 ** len(N_OUTPUTS_PER_TCN_BLOCK) - 1
)
N_TIME_STEPS_TOTAL = N_TIME_STEPS_FOR_PREDICTION + RECEPTIVE_FIELD_SIZE - 1
TIME_GRID = tf.cast(
    tf.linspace(0, 1, N_TIME_STEPS_TOTAL), dtype=tf.keras.backend.floatx()
)
