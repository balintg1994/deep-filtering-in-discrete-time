import pandas as pd


class EmpiricalStatisticsComputer:
    MC_SAMPLES_AXIS_NAME = "sample_id"
    LATENT_DIMENSION_LEVEL = "dim"
    EXPECTED_COLUMN_NAME = "time_average"

    @classmethod
    def compute(cls, df: pd.DataFrame) -> pd.DataFrame:
        assert df.columns == ["time_average"], (
            f"Expected df with unique column named '{cls.EXPECTED_COLUMN_NAME}'"
        )
        index = df.index
        assert isinstance(index, pd.Index), (
            "The index of a pandas df must be either \
            of 'pd.Index' or 'pd.MultiIndex' type. "
        )
        if isinstance(index, pd.MultiIndex):
            assert index.nlevels == 2, "Expected df with pd.MultiIndex with 2 levels. "
            assert index.names == [
                cls.MC_SAMPLES_AXIS_NAME,
                cls.LATENT_DIMENSION_LEVEL,
            ], (
                f"Expected df with pd.MultiIndex with 2 levels \
                named '[{cls.MC_SAMPLES_AXIS_NAME}, {cls.LATENT_DIMENSION_LEVEL}]'."
            )
            return df.groupby(cls.LATENT_DIMENSION_LEVEL).describe()
        else:  # pd.Index
            assert index.nlevels == 1, "Expected df with pd.Index with 1 level. "
            assert index.name == "sample_id", (
                f"Expected df with pd.Index named '{cls.MC_SAMPLES_AXIS_NAME}'"
            )
            return df.describe()
