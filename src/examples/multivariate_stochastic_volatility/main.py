# ruff: noqa: E402

from __future__ import annotations

import argparse
import datetime
import logging

logging.basicConfig(level=logging.INFO)
import os
from pathlib import Path

import tensorflow as tf

tf.keras.backend.set_floatx("float32")

from src.constants import DEFAULT_BASE_PATH, TCN_FILTER_NAME
from src.examples.multivariate_stochastic_volatility.parameters import (
    DEFAULT_TWO_DIMENSIONAL_MODEL_PARAMETERS,
    N_OUTPUTS_PER_TCN_BLOCK,
    N_TEST_SAMPLES,
    N_TRAIN_SAMPLES,
    QUANTILE_LEVELS_TO_LEARN,
    TCN_BATCH_SIZE,
    TCN_DROPOUT_RATE,
    TCN_EPOCHS,
    TCN_INITIAL_LR,
    TCN_KERNEL_SIZE,
    TCN_L_WARMUP_STEPS,
    TCN_LR_ALPHA,
    TCN_LR_DECAY_STEPS,
    TCN_LR_WARMUP_TARGET,
    TCN_N_NEURONS_PER_READOUT_LAYER_EXCLUDING_LAST,
    TIME_GRID,
)
from src.examples.utilities.generate_tables import (
    generate_computational_times_table,
    generate_taar_statistics_table,
    generate_tanfnar_statistics_table,
    generate_tanfnrr_statistics_table,
    generate_tarr_statistics_table,
)
from src.examples.utilities.plots.plotting import (
    plot_multidimensional_covariance_matrix_forecasts_on_random_samples,
)
from src.filters.base_filter import FitMetaData, PredictionMetaData
from src.filters.neural_network_filters.loss_function.combined_filtering_loss_function import (  # noqa: E501
    CombinedFilteringLoss,
)
from src.filters.neural_network_filters.tcn_filter import TCNFilter
from src.filters.neural_network_filters.tcn_tf_implementation import (
    TemporalConvolutionalNetwork,
)
from src.hidden_markov_models.stochastic_volatility.multivariate import (
    MultivariateWishartModel,
    MultivariateWishartParameters,
)
from src.models.filtering_results import FilteringPredictionByEstimator
from src.models.target_observation import TargetObservations

FIT_ESTIMATORS = True

argument_parser = argparse.ArgumentParser()
argument_parser.add_argument("dim", type=int, help="Number of risky assets. ")
args = argument_parser.parse_args()

if FIT_ESTIMATORS:
    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    results_path = (
        DEFAULT_BASE_PATH
        / "multivariate_wishart_stochastic_volatility"
        / f"d={args.dim}"
        / f"{current_time}"
    )
    os.makedirs(results_path, exist_ok=True)

    # Set up the stochastic model
    if args.dim == 2:
        parameters = DEFAULT_TWO_DIMENSIONAL_MODEL_PARAMETERS
    else:
        parameters = MultivariateWishartParameters.generate_random_parameters(
            dimension=args.dim
        )

    experiment = MultivariateWishartModel(parameters=parameters)

    training_data = tf.data.Dataset.from_generator(
        lambda: experiment.generate_batch_of_training_data(
            batch_size=TCN_BATCH_SIZE,
            time_grid=TIME_GRID,
        ),
        output_signature=(
            tf.TensorSpec(
                shape=(TCN_BATCH_SIZE, len(TIME_GRID), args.dim),
                dtype=tf.keras.backend.floatx(),
            ),
            tf.TensorSpec(
                shape=(TCN_BATCH_SIZE, len(TIME_GRID), args.dim**2),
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

    # Neural Network filters
    filtering_loss = CombinedFilteringLoss(
        quantile_levels_to_learn=QUANTILE_LEVELS_TO_LEARN,
    )
    learning_rate = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=TCN_INITIAL_LR,
        decay_steps=TCN_LR_DECAY_STEPS,
        alpha=TCN_LR_ALPHA,
        warmup_target=TCN_LR_WARMUP_TARGET,
        warmup_steps=TCN_L_WARMUP_STEPS,
    )
    tcn_estimator = TCNFilter(
        input_dimension=experiment.observation_dim,
        output_dimension=experiment.state_dim,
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

    target_df = TargetObservations.extract_states_from_dataset(
        test_data,
        exclude_first_n_time_steps=tcn_estimator.temporal_conv_net.receptive_field_size
        - 1,
    )
    filter_predictions = {
        TCN_FILTER_NAME: tcn_predictions,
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

########################################################
# Generate and Export Tables and Plot for Research Paper
########################################################

generate_computational_times_table(
    output_path=results_path,
    tcn_estimator_fit_metadata=tcn_estimator_fit_metadata,
    tcn_estimator_predictions_metadata=tcn_estimator_predictions_metadata,
)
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

if args.dim == 2:
    generate_taar_statistics_table(
        output_path=results_path,
        filter_predictions=filter_predictions,
        targets=target_df,
    )
    generate_tarr_statistics_table(
        output_path=results_path,
        filter_predictions=filter_predictions,
        targets=target_df,
    )
    plot_multidimensional_covariance_matrix_forecasts_on_random_samples(
        filter_predictions=filter_predictions,
        target_df=target_df,
        output_path=results_path,
        n_samples=5,
        seed=42,
    )
