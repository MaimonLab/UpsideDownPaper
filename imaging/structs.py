"""
Helper classes for structural organization
"""

from typing import Tuple, Dict
from dataclasses import dataclass
from pathlib import Path
from enum import Enum

import numpy as np
import json

class Orientation(Enum):
    """
    Enum for the orientation of the fly.
    """
    UPSIDE_DOWN = "upside_down"
    RIGHT_SIDE_UP = "right_side_up"

@dataclass
class ExperimentSummaryStatistics:
    """
    Summarizes key features of a single
    experiment round.
    """

    heading_corr : np.ndarray
    optimal_lag_timebins : int
    optimal_lag_seconds : float
    pearson_phase_vel : float

    correlation_lag_tseries : np.ndarray
    # masks : np.ndarray[Any, np.dtype[bool]]

    def plot_masks(self):
        pass

    def save(self, path : Path):
        with path.open('w') as f:
            json.dump({
                'heading_corr' : self.heading_corr.tolist(),
                'optimal_lag_timebins' : self.optimal_lag_timebins,
                'optimal_lag_seconds' : self.optimal_lag_seconds,
                'pearson_phase_vel' : self.pearson_phase_vel,
                # 'masks' : [mask.tolist() for mask in self.masks],
            }, f)

@dataclass
class Exemplar():
    """
    Organizational structure for readable and
    consistent metadata relating to individual
    examples
    """
    name : str
    path : Path
    time_range : Dict[Orientation, Tuple[float, float]] # seconds

@dataclass
class FlySummary:
    """
    Summarizes all of the experiments for a single fly.
    """
    path : Path
    upside_down : ExperimentSummaryStatistics
    right_side_up : ExperimentSummaryStatistics

    def save(self, path : Path = None):
        if path is None:
            if not (self.path / 'summaries').exists():
                (self.path / 'summaries').mkdir()
            path = self.path / 'summaries'
        
        self.upside_down.save(path / 'upside_down.json')
        self.right_side_up.save(path / 'right_side_up.json')

class NoFileError(Exception):
    pass