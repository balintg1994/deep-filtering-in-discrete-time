import numpy as np
import pandas as pd

from src.constants import DIM_NAME, SAMPLE_ID_NAME


class NumpyToPandasConverter:
    @staticmethod
    def to_df(
        array: np.ndarray,
    ) -> pd.DataFrame:
        n_samples, n_time_steps, dimension = array.shape

        array_reshaped = array.transpose(0, 2, 1).reshape(
            n_samples * dimension, n_time_steps
        )

        index = NumpyToPandasConverter._create_multiindex(n_samples, dimension)
        columns = NumpyToPandasConverter.create_time_grid_names(n_time_steps)

        return pd.DataFrame(array_reshaped, index=index, columns=columns)

    @staticmethod
    def create_time_grid_names(n_time_steps: int) -> list[str]:
        columns = [f"t{t}" for t in range(n_time_steps)]
        return columns

    @staticmethod
    def _create_multiindex(
        n_samples: int,
        state_dim: int,
    ):
        sample_ids = np.repeat(np.arange(n_samples), state_dim)
        dims = np.tile(np.arange(state_dim), n_samples)
        index = pd.MultiIndex.from_arrays(
            [sample_ids, dims], names=[SAMPLE_ID_NAME, DIM_NAME]
        )
        return index


class PandasToNumpyConverter:
    @staticmethod
    def to_numpy(df: pd.DataFrame) -> np.ndarray:
        n_samples = df.index.get_level_values(SAMPLE_ID_NAME).nunique()
        dimension = df.index.get_level_values(DIM_NAME).nunique()
        n_time_steps = len(df.columns)

        array = df.to_numpy().reshape(n_samples, dimension, n_time_steps)
        array = np.transpose(array, (0, 2, 1))
        return array
