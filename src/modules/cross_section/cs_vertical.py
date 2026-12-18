"""Vertical windows for SchemaGAN: the model takes 32 rows, so a taller matrix is cut into 32-row windows.

Windows overlap by 50 % (stride 16 rows). Each window is predicted on its own and the results are blended
back into one matrix: every row is the weighted average of the windows that cover it, with the weight
largest at the window centre (the GAN is least reliable at its top and bottom edge). The first window keeps
full weight above its centre and the last one below its centre, so the top and bottom of the section are
not weakened.
"""

import numpy as np

WINDOW_ROWS = 32  # rows the SchemaGAN model takes
WINDOW_STRIDE = 16  # rows between window starts (50 % overlap)


def window_starts(n_rows: int) -> list:
    """First row of every window; the last window ends exactly at the bottom row."""
    starts = list(range(0, n_rows - WINDOW_ROWS + 1, WINDOW_STRIDE))
    if starts[-1] + WINDOW_ROWS < n_rows:
        starts.append(n_rows - WINDOW_ROWS)
    return starts


def window_weights(first: bool, last: bool) -> np.ndarray:
    """Blend weight per row of one window: 1/16 at the edges rising linearly to 1 at the centre."""
    r = np.arange(WINDOW_ROWS)
    w = np.minimum(r + 1, WINDOW_ROWS - r) / (WINDOW_ROWS / 2)
    if first:
        w[: WINDOW_ROWS // 2] = 1.0  # top of the section: nothing else covers these rows
    if last:
        w[WINDOW_ROWS // 2:] = 1.0  # bottom of the section
    return w


def blend_windows(predictions: list, starts: list, n_rows: int) -> np.ndarray:
    """Weighted average of the window predictions (each WINDOW_ROWS x n_cols) into an (n_rows x n_cols) matrix."""
    acc = np.zeros((n_rows, predictions[0].shape[1]))
    wts = np.zeros(n_rows)
    for k, (pred, start) in enumerate(zip(predictions, starts)):
        w = window_weights(first=(k == 0), last=(k == len(starts) - 1))
        acc[start:start + WINDOW_ROWS] += pred * w[:, None]
        wts[start:start + WINDOW_ROWS] += w
    return acc / wts[:, None]


def full_to_rows(full: np.ndarray, frame_full: dict, frame_target: dict, keep: np.ndarray) -> np.ndarray:
    """Resample a full-resolution Ic matrix to the (coarser) rows of another frame.

    Each target row is the mean of the full rows whose centre falls in it. `keep` is the target frame's ground mask
    (True = cell kept); masked cells stay NaN so the result matches that frame exactly.
    Inputs: full (n_full x n_cols, NaN above ground), the two frames, keep (n_target x n_cols).
    Output: (n_target x n_cols) matrix."""
    n_target = frame_target["n_rows"]
    # target row of every full row, from its centre depth below the top
    depth = (np.arange(full.shape[0]) + 0.5) * frame_full["row_height_m"]
    target_row = np.minimum((depth // frame_target["row_height_m"]).astype(int), n_target - 1)
    out = np.full((n_target, full.shape[1]), np.nan)
    for r in range(n_target):
        with np.errstate(all="ignore"):  # all-NaN blocks give NaN, handled by `keep`
            out[r] = np.nanmean(full[target_row == r], axis=0)
    out[~keep] = np.nan
    return out
