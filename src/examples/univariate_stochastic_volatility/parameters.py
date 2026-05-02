from __future__ import annotations

import tensorflow as tf

from src.hidden_markov_models.stochastic_volatility.univariate import (
    StochasticVolatilityModelParameters,
)
from src.models.gaussian_distribution_parameters import (
    UnivariateGaussianDistributionParameters,
)
from src.models.quantile_level import QuantileLevel

# OBSERVATION_DIM = 1
# STATE_DIM = 1

QUANTILE_LEVELS_TO_LEARN = [
    QuantileLevel(0.05),
    QuantileLevel(0.95),
]

VOLATILITY_MODEL_PARAMETERS = StochasticVolatilityModelParameters(
    initial_state_distribution_parameters=UnivariateGaussianDistributionParameters(
        mean=0.5,
        std=0.5,
    ),
    state_noise_parameters=UnivariateGaussianDistributionParameters(mean=0.0, std=1.0),
    observation_noise_parameters=UnivariateGaussianDistributionParameters(
        mean=0.0, std=1.0
    ),
    correlation_state_and_observation_noise=-0.3,
    asset_mean_return=0.05,
    volatility_of_hidden_state=0.5,
    mean_reversion_level_for_latent_state=0.5,
)


N_TRAIN_SAMPLES = 2_000_000
N_TEST_SAMPLES = 1000

N_OUTPUTS_PER_TCN_BLOCK = [64, 32]
TCN_KERNEL_SIZE = 5
TCN_N_NEURONS_PER_READOUT_LAYER_EXCLUDING_LAST = [16, 8, 4]
TCN_DROPOUT_RATE = 0.0
TCN_BATCH_SIZE = 2**13
TCN_EPOCHS = 1
TCN_INITIAL_LR = 0.02
TCN_LR_DECAY_STEPS = (N_TRAIN_SAMPLES // TCN_BATCH_SIZE) + (
    1 if N_TEST_SAMPLES % TCN_BATCH_SIZE == 0 else 0
)
TCN_LR_ALPHA = 1e-3 // TCN_INITIAL_LR
TCN_LR_WARMUP_TARGET = 0.05
TCN_LR_WARMUP_STEPS = 10


SISR_NUMBER_OF_PARTICLES = 500

N_TIME_STEPS_FOR_PREDICTION = 100
RECEPTIVE_FIELD_SIZE = 1 + (TCN_KERNEL_SIZE - 1) * (
    2 ** len(N_OUTPUTS_PER_TCN_BLOCK) - 1
)
N_TIME_STEPS_TOTAL = N_TIME_STEPS_FOR_PREDICTION + RECEPTIVE_FIELD_SIZE - 1
TIME_GRID = tf.cast(
    tf.linspace(0, 1, N_TIME_STEPS_TOTAL), dtype=tf.keras.backend.floatx()
)
