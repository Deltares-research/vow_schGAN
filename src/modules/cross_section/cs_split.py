"""Split a long cross-section into overlapping windows of a few tests each.

SchemaGAN works with about 5-6 tests per section. A long section (e.g. an 8 km dike
stretch with 10 boreholes) is therefore cut into windows of `window_size` tests, sorted
along the line. The windows are spread evenly from the first to the last test; the first
window starts at the first test and the last one ends at the last test, so no test is left
out and neighbouring windows share at least `window_overlap` tests:

    n = 10, size 6, overlap 2  ->  tests 1-6 and 5-10
    n = 8,  size 6, overlap 2  ->  tests 1-6 and 3-8
    n = 20, size 6, overlap 2  ->  5 windows

Each window covers its first to its last test plus a margin on both sides (default half
the median test spacing). The ground profile is cropped to that range, despiked with a
rolling median and thinned: the raw profile is sampled every ~0.8 m while a window column
is several metres wide.
"""

import math
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_WINDOW_OVERLAP = 2
PROFILE_SPACING_M = 5.0  # spacing of the cleaned window profile
PROFILE_MEDIAN_POINTS = 5  # rolling-median width (points) used to remove spikes
MIN_MARGIN_M = 50.0  # margin when the window has a single test


def parse_optional_number(cell) -> Optional[float]:
    """A guide cell as a number; empty / NaN -> None."""
    # Missing values come as None, NaN (pandas) or blank text
    if cell is None or (isinstance(cell, float) and np.isnan(cell)) or not str(cell).strip():
        return None
    return float(str(cell).strip().replace(",", "."))  # accept a decimal comma


def window_ranges(n_tests: int, size: int, overlap: int) -> List[Tuple[int, int]]:
    """(first, last) index (inclusive) of each window over `n_tests` sorted tests."""
    # Validate the settings before computing anything
    if size < 2:
        raise ValueError(f"window_size must be at least 2, got {size}")
    if not 0 <= overlap < size:
        raise ValueError(f"window_overlap must be between 0 and window_size - 1, got {overlap} (size {size})")
    # Everything fits in one window
    if n_tests <= size:
        return [(0, n_tests - 1)]
    # Fewest windows that cover all tests with at least `overlap` shared tests between neighbours
    n_windows = math.ceil((n_tests - size) / (size - overlap)) + 1
    # Spread the start indices evenly; the first starts at test 0 and the last ends at the last test
    starts = np.rint(np.linspace(0, n_tests - size, n_windows)).astype(int)
    return [(int(s), int(s) + size - 1) for s in starts]


def window_bounds(distances: np.ndarray, line_length_m: float, margin_m: Optional[float]) -> Tuple[float, float]:
    """(left, right) distance along the line: first to last test plus the margin, clipped to the line."""
    d = np.sort(np.asarray(distances, dtype=float))  # tests ordered along the line
    # Default margin: half the typical spacing between neighbouring tests
    if margin_m is None:
        gaps = np.diff(d)
        margin_m = 0.5 * float(np.median(gaps)) if len(gaps) else MIN_MARGIN_M
    # Clip to the line so the window never extends beyond it
    return max(0.0, float(d[0]) - margin_m), min(line_length_m, float(d[-1]) + margin_m)


def clean_profile(profile: pd.DataFrame, left_m: float, right_m: float,
                  spacing_m: float = PROFILE_SPACING_M, median_points: int = PROFILE_MEDIAN_POINTS) -> pd.DataFrame:
    """Profile cropped to [left_m, right_m], elevations despiked, resampled every `spacing_m`.

    Input columns: dist, x, y, elev_nap (gaps already filled). Output keeps the original
    `dist` values (distance along the full line), so the frame bounds stay valid.
    """
    p = profile.sort_values("dist")
    # Keep one spacing of extra points on both sides so the interpolation covers the window ends
    inside = p[(p["dist"] >= left_m - spacing_m) & (p["dist"] <= right_m + spacing_m)]
    # A rolling median removes isolated spikes and end artefacts without smoothing real slopes
    elev = inside["elev_nap"].rolling(median_points, center=True, min_periods=1).median()
    # New regular grid in distance along the line, always including the right end
    grid = np.unique(np.r_[np.arange(left_m, right_m, spacing_m), right_m])
    out = pd.DataFrame({"dist": grid})
    # Interpolate coordinates and the despiked elevation onto the grid
    for column, values in (("x", inside["x"]), ("y", inside["y"]), ("elev_nap", elev)):
        out[column] = np.interp(grid, inside["dist"], values)
    return out.round({"dist": 3, "x": 3, "y": 3, "elev_nap": 3})


def window_label(index: int, count: int) -> str:
    """File-name suffix of window `index` (1-based) of `count`, e.g. '1of2'."""
    return f"{index}of{count}"
