"""Container shared by the loaders: one manifest row per session and its ROI x time series."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    manifest: pd.DataFrame          # one row per session, in the same order as `timeseries`
    timeseries: list[np.ndarray]    # each (n_rois, n_timepoints)
    package_name: str
    variant: str
