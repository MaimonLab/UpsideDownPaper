"""
Analyses showing just exemplar flies
"""
from typing import Union, TYPE_CHECKING, Optional, Tuple, Callable, List
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
from scipy.signal import sosfiltfilt, butter

from siffpy import SiffReader
from sifftrac.ros import find_experiment_containing_timestamp
from siffroi import load_rois

from siffpy.siffmath import phase as siffphase
from siffpy.siffmath.fluorescence import dFoF, FluorescenceVector
from siffpy.siffmath.fluorescence.baseline_methods import nth_percentile

from siffplot.siffpy import (
    fluorescence_heatmap, plot_phase,
    add_cbar, plot_phase_heading_rolling_correlations
)

from siffplot.sifftrac import plot_fictrac_heading


from .structs import (
    ExperimentSummaryStatistics, Exemplar, FlySummary, NoFileError,
    Orientation
)

# the flies with individual examples
PRIMARY_EJEMPLOS : List[Exemplar] = [
    Exemplar(
        name = 'pretty good',
        path = Path('2024-12-11-bergamo/2024-12-11/R60D05_jGCaMP7f_tdTomato/Fly1'),
        time_range = {
            Orientation.UPSIDE_DOWN : (60, 180),
            Orientation.RIGHT_SIDE_UP : (100, 220),
        }
    ),
    Exemplar(
        name = 'fair',
        path = Path('2024-12-11-bergamo/2024-12-11/R60D05_jGCaMP7f_tdTomato/Fly2'),
        time_range = {
            Orientation.UPSIDE_DOWN : (160, 280),
            Orientation.RIGHT_SIDE_UP : (240, 360),
        }
    ),
    Exemplar(
        name = 'terrible',
        path = Path('2024-12-13-bergamo/2024-12-13/R60D05_jGCaMP7f_tdTomato/Fly3'),
        time_range = {
            Orientation.UPSIDE_DOWN : (60, 180),
            Orientation.RIGHT_SIDE_UP : (180, 300),
        }
    )
]
