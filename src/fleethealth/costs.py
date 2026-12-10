"""Cost matrix and window classes of the IDA 2024 Industrial Challenge (Scania Component X).

Copied from `2024_IDA_challenge_v2.pdf` (and Table 1 of the dataset paper, Kharazian et al.,
Scientific Data 12:493, 2025); values defined by Scania's experts, not by this project.

Rows are the actual class, columns the predicted class. Cost_0_m is an unnecessary workshop check;
Cost_n_m with n > 0 is a missed or late alarm (breakdown or replanning of the transport mission).
Classes are time windows before the failure of Component X: 0 more than 48 time units before
(or no failure), 1 48 to 24, 2 24 to 12, 3 12 to 6, 4 6 to 0.
"""

from __future__ import annotations

import numpy as np

N_CLASSES = 5
COST_MATRIX = np.array(
    [
        [0, 7, 8, 9, 10],
        [200, 0, 7, 8, 9],
        [300, 200, 0, 7, 8],
        [400, 300, 200, 0, 7],
        [500, 400, 300, 200, 0],
    ],
    dtype=np.int64,
)
# Upper edge of each window, in time units before failure (class 4 is the last 6 units).
WINDOW_EDGES = (48.0, 24.0, 12.0, 6.0)


def challenge_cost(y_true, y_pred) -> int:
    """Total_cost = sum over instances of Cost[actual, predicted]."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same length")
    if y_true.size and (min(y_true.min(), y_pred.min()) < 0 or max(y_true.max(), y_pred.max()) > 4):
        raise ValueError("classes must be in 0..4")
    return int(COST_MATRIX[y_true, y_pred].sum())


def window_class(time_to_failure) -> np.ndarray:
    """Class of a readout from the time left before the failure (NaN: unknown, e.g. censored).

    The challenge does not say which side of each edge is closed; here a window includes its
    upper edge: 4 for 0 <= t <= 6, 3 for 6 < t <= 12, 2 for 12 < t <= 24, 1 for 24 < t <= 48,
    0 for t > 48.
    """
    t = np.asarray(time_to_failure, dtype=float)
    out = np.full(t.shape, np.nan)
    out[t > 48] = 0
    out[(t > 24) & (t <= 48)] = 1
    out[(t > 12) & (t <= 24)] = 2
    out[(t > 6) & (t <= 12)] = 3
    out[(t >= 0) & (t <= 6)] = 4
    return out


def readout_class(time_step, study_length, repaired) -> np.ndarray:
    """Class of training readouts from train_tte.csv.

    Repaired vehicles (in_study_repair = 1): window of the time left to the repair. Censored
    vehicles (in_study_repair = 0): class 0 when more than 48 units remain to the end of the
    study; unknown (NaN) closer to the end, since the component could fail just after it.
    """
    left = np.asarray(study_length, dtype=float) - np.asarray(time_step, dtype=float)
    cls = window_class(left)
    censored = np.asarray(repaired) == 0
    return np.where(censored & (left <= 48), np.nan, np.where(censored, 0, cls))
