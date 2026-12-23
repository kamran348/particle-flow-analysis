"""Summary statistics with explicit particle-speed and vector-speed meanings."""
#flake8: noqa
from __future__ import annotations

import numpy as np
import pandas as pd

from .ptv import VelocityField


def summarize_field(field: VelocityField, segments: pd.DataFrame) -> dict:
    accepted = segments.loc[segments.selected.astype(bool)]
    if accepted.empty:
        stats = {name: None for name in ("mean_speed", "median_speed", "max_speed", "mean_u", "mean_v")}
    else:
        weights = accepted.dt_s.to_numpy(float)
        stats = {
            "mean_speed": float(np.average(accepted.speed, weights=weights)),
            "median_speed": float(accepted.speed.median()),
            "max_speed": float(accepted.speed.max()),
            "mean_u": float(np.average(accepted.vx, weights=weights)),
            "mean_v": float(np.average(accepted.vy, weights=weights)),
        }
    return {"position_unit": field.position_unit, "velocity_unit": field.velocity_unit,
            "valid_vector_fraction": float(field.valid.mean()), **stats,
            "statistics_basis": "Selected particle movement segments; means weighted by elapsed time, median unweighted.",
            "speed_map_definition": "Time-weighted mean particle speed in each grid cell. "
                                    "Cells with no selected movements are assigned scalar speed 0; "
                                    "nonempty cells below min_samples remain undefined. "
                                    "Sample counts and validity identify measurement support.",
            "vector_definition": "Time-weighted mean particle velocity components in each grid cell.",
            "streamlines_definition": "Streamlines of the mean velocity field, not individual particle trajectories."}
