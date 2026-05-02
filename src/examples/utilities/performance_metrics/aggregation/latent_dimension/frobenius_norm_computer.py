import numpy as np
import pandas as pd


class NormalizedFrobeniusNormComputer:
    LATENT_SPACE_AXIS_NAME = "dim"
    MC_SAMPLES_AXIS_NAME = "sample_id"
    TIME_AXIS_NAME = "time_steps"

    @classmethod
    def compute(cls, matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Compute Frobenius norms for each sample_id and each time step.

        Parameters:
        - matrix: pd.DataFrame
            MultiIndex (sample_id, dim) rows, time steps as columns

        Returns:
        - pd.DataFrame: indexed by sample_id, columns = time steps
        """
        matrix = matrix.reset_index().melt(
            id_vars=[cls.MC_SAMPLES_AXIS_NAME, cls.LATENT_SPACE_AXIS_NAME],
            var_name=cls.TIME_AXIS_NAME,
            value_name="residual",
        )
        latent_dim = matrix[cls.LATENT_SPACE_AXIS_NAME].nunique()

        frobenius_norms = matrix.groupby(
            [cls.TIME_AXIS_NAME, cls.MC_SAMPLES_AXIS_NAME]
        ).apply(lambda df: np.sqrt((df["residual"] ** 2).sum())) / np.sqrt(latent_dim)

        return frobenius_norms.unstack(cls.TIME_AXIS_NAME)
