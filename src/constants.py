from __future__ import annotations

from pathlib import Path

# AXIS_FOR_BATCH_SIZE = 0
# AXIS_FOR_N_TIME_STEPS = 1
AXIS_FOR_OUTPUT_DIM = 2
# AXIS_FOR_STATISTIC_TO_BE_ESTIMATED = 3

INDEX_VALUE_FOR_CONDITIONAL_MEAN = 0

CONDITIONAL_MEAN_NAME = "conditional-mean"
CONDITIONAL_QUANTILE_NAME = "conditional-quantile"

TCN_FILTER_NAME = "tcn-filter"
SIS_R_PARTICLE_FILTER_NAME = "sis-r-particle-filter"

SAMPLE_ID_NAME = "sample_id"
DIM_NAME = "dim"

TIME_GRID_FILE_NAME = "time-grid"
STATES_FILE_NAME = "states"
OBSERVATIONS_FILE_NAME = "observations"

DEFAULT_BASE_PATH = Path("./results/")
