from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
import tensorflow as tf

from src.constants import OBSERVATIONS_FILE_NAME, STATES_FILE_NAME, TIME_GRID_FILE_NAME
from src.models.converter import NumpyToPandasConverter, PandasToNumpyConverter
from src.models.custom_errors import ShapeMismatchError


@dataclasses.dataclass
class DataSet:
    time_grid: tf.Tensor
    states: tf.Tensor  # Shape: (n_samples, n_time_steps, state_dim)
    observations: tf.Tensor  # Shape: (n_samples, n_time_steps, obs_dim)

    def __post_init__(self):
        self._ensure_valid_shapes()
        self._ensure_matching_samples()
        self._ensure_matching_time_steps()

    def _ensure_valid_shapes(self):
        if len(self.states.shape) != 3:
            raise ShapeMismatchError(
                "States must have shape (n_samples, n_time_steps, state_dim)."
            )
        if len(self.observations.shape) != 3:
            raise ShapeMismatchError(
                "Observations must have shape (n_samples, n_time_steps, obs_dim)."
            )

    def _ensure_matching_samples(self):
        if self.states.shape[0] != self.observations.shape[0]:
            raise ShapeMismatchError(
                "Number of samples in states and observations must match."
            )

    def _ensure_matching_time_steps(self):
        if (
            self.states.shape[1] != self.observations.shape[1]
            or len(self.time_grid) != self.observations.shape[1]
        ):
            raise ShapeMismatchError(
                "Number of time steps in time_grid, states and observations must all match."  # noqa: E501
            )

    @property
    def n_samples(self) -> int:
        return self.states.shape[0]

    @property
    def n_time_steps(self) -> int:
        return len(self.time_grid)

    @property
    def state_dim(self) -> int:
        return self.states.shape[2]

    @property
    def obs_dim(self) -> int:
        return self.observations.shape[2]

    def save_to_csv(self, directory_path: Path):
        states_df = NumpyToPandasConverter.to_df(self.states.numpy())
        observations_df = NumpyToPandasConverter.to_df(self.observations.numpy())
        time_cols = NumpyToPandasConverter.create_time_grid_names(self.n_time_steps)
        times_df = pd.DataFrame(self.time_grid.numpy(), index=time_cols)

        times_df.to_csv(directory_path / f"{TIME_GRID_FILE_NAME}.csv")
        states_df.to_csv(directory_path / f"{STATES_FILE_NAME}.csv")
        observations_df.to_csv(directory_path / f"{OBSERVATIONS_FILE_NAME}.csv")

    @classmethod
    def load_from_csv(cls, directory_path: Path) -> DataSet:
        times_df = pd.read_csv(
            directory_path / f"{TIME_GRID_FILE_NAME}.csv", index_col=[0]
        )
        states_df = pd.read_csv(
            directory_path / f"{STATES_FILE_NAME}.csv", index_col=[0, 1]
        )
        observations_df = pd.read_csv(
            directory_path / f"{OBSERVATIONS_FILE_NAME}.csv", index_col=[0, 1]
        )

        states_np = PandasToNumpyConverter.to_numpy(states_df)
        observations_np = PandasToNumpyConverter.to_numpy(observations_df)
        times_np = times_df.to_numpy()

        return cls(
            time_grid=tf.convert_to_tensor(times_np, dtype=tf.keras.backend.floatx()),
            states=tf.convert_to_tensor(states_np, dtype=tf.keras.backend.floatx()),
            observations=tf.convert_to_tensor(
                observations_np, dtype=tf.keras.backend.floatx()
            ),
        )

    def to_dict(self) -> dict:
        return {
            "time_grid": self.time_grid.numpy().tolist(),
            "states": self.states.numpy().tolist(),
            "observations": self.observations.numpy().tolist(),
        }
