from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.models.converter import NumpyToPandasConverter
from src.models.data_set import DataSet


class TargetObservations:
    @classmethod
    def load_from_csv(
        cls,
        directory_path: Path,
        exclude_first_n_time_steps: int | None = None,
    ) -> pd.DataFrame:
        test_data = DataSet.load_from_csv(directory_path=directory_path)
        target_df = cls.extract_states_from_dataset(
            test_data,
            exclude_first_n_time_steps=exclude_first_n_time_steps,
        )
        return target_df

    @staticmethod
    def extract_states_from_dataset(
        test_data: DataSet,
        exclude_first_n_time_steps: int | None = None,
    ) -> pd.DataFrame:
        states = test_data.states.numpy()
        if exclude_first_n_time_steps:
            input_time_steps = states.shape[1]
            output_time_steps = input_time_steps - exclude_first_n_time_steps
            states = states[:, -output_time_steps:, :]
        return NumpyToPandasConverter.to_df(states)
