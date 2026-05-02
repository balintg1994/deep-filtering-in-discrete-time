import pandas as pd


class TimeAverageComputer:
    TIME_AXIS = 1

    @classmethod
    def compute(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute Time average for each sample_id and each time step.

        Parameters:
        - df: pd.DataFrame
            Index abc (e.g. sample_id) rows, time steps as columns OR
            MultiIndex (abc, dim) rows, time steps as columns

        Returns:
        - pd.DataFrame: indexed by Index abc (respectively MultiIndex (abc, dim))
        """
        return df.mean(axis=cls.TIME_AXIS).to_frame("time_average")
