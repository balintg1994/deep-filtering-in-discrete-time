# ruff: noqa: E402

from __future__ import annotations

import datetime
import logging

logging.basicConfig(level=logging.INFO)
import os
from pathlib import Path

import numpy as np
import tensorflow as tf

tf.keras.backend.set_floatx("float32")

from src.constants import DEFAULT_BASE_PATH, SIS_R_PARTICLE_FILTER_NAME, TCN_FILTER_NAME
from src.examples.lorenz96.parameters import (
    FORCING_PARAMETER,
    N_OUTPUTS_PER_TCN_BLOCK,
    N_TEST_SAMPLES,
    N_TRAIN_SAMPLES,
    OBSERVATION_DIM,
    QUANTILE_LEVELS_TO_LEARN,
    SISR_NUMBER_OF_PARTICLES,
    STATE_DIM,
    TCN_BATCH_SIZE,
    TCN_DROPOUT_RATE,
    TCN_EPOCHS,
    TCN_INITIAL_LR,
    TCN_KERNEL_SIZE,
    TCN_LR_ALPHA,
    TCN_LR_DECAY_STEPS,
    TCN_LR_WARMUP_STEPS,
    TCN_LR_WARMUP_TARGET,
    TCN_N_NEURONS_PER_READOUT_LAYER_EXCLUDING_LAST,
    TIME_GRID,
)
from src.examples.utilities.generate_tables import (
    generate_computational_times_table,
    generate_tanfnar_statistics_table,
    generate_tanfnrr_statistics_table,
)
from src.filters.base_filter import FitMetaData, PredictionMetaData
from src.filters.neural_network_filters.loss_function.combined_filtering_loss_function import (  # noqa: E501
    CombinedFilteringLoss,
)
from src.filters.neural_network_filters.tcn_filter import TCNFilter
from src.filters.neural_network_filters.tcn_tf_implementation import (
    TemporalConvolutionalNetwork,
)
from src.filters.particle_filter.sequential_importance_sampling_with_resampling_estimator import (  # noqa: E501
    SISREstimator,
)
from src.hidden_markov_models.lorenz_96.model_definition import (
    Lorenz96Model,
    Lorenz96Parameters,
)
from src.hidden_markov_models.lorenz_96.noise_distributions import (
    NoStateNoiseMultivariateGaussianObservationNoise,
)
from src.models.filtering_results import FilteringPredictionByEstimator
from src.models.target_observation import TargetObservations

FIT_ESTIMATORS = True


def perturbed_identity_mask(dim: int) -> tf.Tensor:
    cols = tf.range(dim)
    mask = tf.cast((cols % 3) != 2, dtype=tf.keras.backend.floatx())
    return mask


if FIT_ESTIMATORS:
    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    results_path = (
        DEFAULT_BASE_PATH
        / "lorenz_96"
        / "case_2"
        / f"d={STATE_DIM}"
        / f"{current_time}"
    )
    os.makedirs(results_path, exist_ok=True)

    # Set up the stochastic model
    noise_distribution = NoStateNoiseMultivariateGaussianObservationNoise(
        state_dim=STATE_DIM,
        obs_dim=OBSERVATION_DIM,
        gaussian_mean=tf.zeros(OBSERVATION_DIM),
        gaussian_cov=tf.eye(OBSERVATION_DIM),
    )
    observation_mask = perturbed_identity_mask(STATE_DIM)

    def observation_function(x):
        return x * observation_mask

    def log_of_conditional_pdf_of_observation_given_state(x, y, dt):
        return -0.5 * tf.reduce_sum(
            tf.square(y - x * observation_mask), axis=1
        ) - tf.cast(
            0.5 * OBSERVATION_DIM * tf.math.log(2.0 * np.pi),
            dtype=tf.keras.backend.floatx(),
        )

    params = Lorenz96Parameters(
        dim=STATE_DIM,
        forcing_parameter=FORCING_PARAMETER,
        noise_distribution=noise_distribution,
        observation_function=observation_function,
        log_of_conditional_pdf_of_observation_given_state=log_of_conditional_pdf_of_observation_given_state,
    )

    experiment = Lorenz96Model(parameters=params)

    training_data = tf.data.Dataset.from_generator(
        lambda: experiment.generate_batch_of_training_data(
            batch_size=TCN_BATCH_SIZE,
            time_grid=TIME_GRID,
        ),
        output_signature=(
            tf.TensorSpec(
                shape=(TCN_BATCH_SIZE, len(TIME_GRID), OBSERVATION_DIM),
                dtype=tf.keras.backend.floatx(),
            ),
            tf.TensorSpec(
                shape=(TCN_BATCH_SIZE, len(TIME_GRID), STATE_DIM),
                dtype=tf.keras.backend.floatx(),
            ),
        ),
    ).prefetch(tf.data.AUTOTUNE)

    test_data = experiment.generate_monte_carlo_samples(
        n_samples=N_TEST_SAMPLES,
        time_grid=TIME_GRID,
    )

    test_data.save_to_csv(
        directory_path=results_path,
    )

    # TCN Neural Network filters
    filtering_loss = CombinedFilteringLoss(
        quantile_levels_to_learn=QUANTILE_LEVELS_TO_LEARN,
    )
    learning_rate = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=TCN_INITIAL_LR,
        decay_steps=TCN_LR_DECAY_STEPS,
        alpha=TCN_LR_ALPHA,
        warmup_target=TCN_LR_WARMUP_TARGET,
        warmup_steps=TCN_LR_WARMUP_STEPS,
    )
    tcn_estimator = TCNFilter(
        input_dimension=OBSERVATION_DIM,
        output_dimension=STATE_DIM,
        time_grid=TIME_GRID,
        quantile_levels=QUANTILE_LEVELS_TO_LEARN,
        n_outputs_per_tcn_block=N_OUTPUTS_PER_TCN_BLOCK,
        kernel_size=TCN_KERNEL_SIZE,
        n_neurons_per_readout_layer_excluding_last=TCN_N_NEURONS_PER_READOUT_LAYER_EXCLUDING_LAST,
        dropout_rate=TCN_DROPOUT_RATE,
        learning_rate=learning_rate,
        loss_function=filtering_loss,
    )
    tcn_estimator.fit(
        dataset=training_data,
        n_train_samples=N_TRAIN_SAMPLES,
        batch_size=TCN_BATCH_SIZE,
        epochs=TCN_EPOCHS,
    )
    tcn_estimator_fit_metadata = tcn_estimator.get_latest_fit_metadata()
    tcn_estimator_fit_metadata.to_json(results_path)

    tcn_predictions = tcn_estimator.predict(
        observations=test_data.observations,
    )
    tcn_estimator_predictions_metadata = tcn_estimator.get_latest_prediction_metadata()
    tcn_estimator_predictions_metadata.to_json(results_path)

    # b) SIS-R particle filter
    sis_r_estimator = SISREstimator(
        time_grid=TIME_GRID,
        number_of_particles=SISR_NUMBER_OF_PARTICLES,
        hidden_markov_model=experiment,
        quantile_levels=QUANTILE_LEVELS_TO_LEARN,
    )
    sis_r_estimator.fit(
        dataset=test_data,
    )
    sisr_estimator_fit_metadata = sis_r_estimator.get_latest_fit_metadata()
    sisr_estimator_fit_metadata.to_json(results_path)

    sisr_predictions = sis_r_estimator.predict(
        # SIS-R estimator only supports in-sample prediction
        observations=test_data.observations,
        no_prediction_for_first_n_time_steps=tcn_estimator.temporal_conv_net.receptive_field_size
        - 1,
    )
    sisr_estimator_predictions_metadata = (
        sis_r_estimator.get_latest_prediction_metadata()
    )
    sisr_estimator_predictions_metadata.to_json(results_path)

    target_df = TargetObservations.extract_states_from_dataset(
        test_data,
        exclude_first_n_time_steps=tcn_estimator.temporal_conv_net.receptive_field_size
        - 1,
    )
    filter_predictions = {
        TCN_FILTER_NAME: tcn_predictions,
        SIS_R_PARTICLE_FILTER_NAME: sisr_predictions,
    }
    filter_predictions = FilteringPredictionByEstimator(predictions=filter_predictions)
    filter_predictions.save_to_csv(results_path)
else:
    logging.info("Loading the predictions and targets. ")
    results_path = Path(
        input("Please type the absolute path to load the results from. ")
    )
    tcn_receptive_field_size = (
        TemporalConvolutionalNetwork.compute_receptive_field_size(
            number_of_residual_blocks=len(N_OUTPUTS_PER_TCN_BLOCK),
            kernel_size=TCN_KERNEL_SIZE,
        )
    )
    target_df = TargetObservations.load_from_csv(
        directory_path=results_path,
        exclude_first_n_time_steps=tcn_receptive_field_size - 1,
    )
    filter_predictions = FilteringPredictionByEstimator.load_from_csv(
        directory_path=results_path,
    )
    tcn_estimator_fit_metadata = FitMetaData.load_from_json(
        results_path, TCNFilter.__name__
    )
    tcn_estimator_predictions_metadata = PredictionMetaData.load_from_json(
        results_path, TCNFilter.__name__
    )
    sisr_estimator_fit_metadata = FitMetaData.load_from_json(
        results_path, SISREstimator.__name__
    )

########################################################
# Generate and Export Tables and Plot for Research Paper
########################################################

generate_tanfnar_statistics_table(
    output_path=results_path,
    filter_predictions=filter_predictions,
    targets=target_df,
)

generate_tanfnrr_statistics_table(
    output_path=results_path,
    filter_predictions=filter_predictions,
    targets=target_df,
)

generate_computational_times_table(
    output_path=results_path,
    tcn_estimator_fit_metadata=tcn_estimator_fit_metadata,
    tcn_estimator_predictions_metadata=tcn_estimator_predictions_metadata,
    sisr_estimator_fit_metadata=sisr_estimator_fit_metadata,
)
