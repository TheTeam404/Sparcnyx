"""
Peak Detection Algorithm for Spectral Data.

This module provides the core functionality for identifying peaks in 1D spectral
data. It serves as a robust wrapper around the powerful `scipy.signal.find_peaks`
method, tailoring it for spectroscopic use cases and integrating it with the
Sparcnyx error handling and data standards.

The primary function, `find_spectral_peaks`, is designed to be the definitive
peak-finding engine for the application, offering control over key parameters
like height, prominence, and width.
"""

from typing import Dict, List, Optional, Union
import numpy as np
from scipy.signal import find_peaks

# Assuming project structure for imports
from core.errors import SparcnyxInvalidDataError, SparcnyxProcessingError

# Type alias for numeric arrays for enhanced readability
NumericArray = Union[np.ndarray, List[float]]


def find_spectral_peaks(
    x: NumericArray,
    y: NumericArray,
    height: Optional[float] = None,
    prominence: Optional[float] = None,
    width: Optional[float] = None
) -> List[Dict[str, float]]:
    """
    Identifies peaks in a 1D spectrum with customizable parameters.

    This function finds all local maxima that meet specified criteria for height,
    prominence, and width.

    - **Height:** The minimum intensity value for a point to be considered a peak.
    - **Prominence:** A measure of how much a peak stands out from the
      surrounding baseline. It is the vertical distance between the peak's summit
      and its lowest contour line that does not contain a higher peak. It's a
      highly effective parameter for filtering out minor noise peaks.
    - **Width:** The width of the peak in data points, measured at a vertical
      level relative to the peak's prominence.

    Args:
        x: The 1D array of x-values (e.g., wavelength, Raman shift).
        y: The 1D array of y-values (intensity).
        height: The minimum required height of a peak.
        prominence: The minimum required prominence of a peak.
        width: The minimum required width of a peak in data points.

    Returns:
        A list of dictionaries, where each dictionary represents a found peak
        and contains the following keys:
        - `index`: The integer index of the peak in the input arrays.
        - `x_position`: The x-value (e.g., wavelength) of the peak.
        - `height`: The y-value (intensity) of the peak summit.
        - `prominence`: The calculated prominence of the peak.
        - `width`: The calculated width of the peak in data points.

    Raises:
        SparcnyxInvalidDataError: If input arrays are invalid or mismatched.
        SparcnyxProcessingError: If the underlying SciPy function fails.
    """
    # --- Input Validation and Preparation ---
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            message="Input arrays 'x' and 'y' must be 1D."
        )
    if x_arr.shape != y_arr.shape:
        raise SparcnyxInvalidDataError(
            message=f"Shape mismatch: x has shape {x_arr.shape} but y has {y_arr.shape}."
        )
    if x_arr.size == 0:
        return [] # Return empty list for empty input

    # Validate optional parameters
    if height is not None and height < 0:
        raise SparcnyxInvalidDataError(parameter="height", value=height, expected_range="Must be non-negative.")
    if prominence is not None and prominence < 0:
        raise SparcnyxInvalidDataError(parameter="prominence", value=prominence, expected_range="Must be non-negative.")
    if width is not None and width < 0:
        raise SparcnyxInvalidDataError(parameter="width", value=width, expected_range="Must be non-negative.")

    # --- Core Algorithm ---
    try:
        # Use SciPy's find_peaks, a highly optimized and robust algorithm.
        # It directly supports all the parameters we need.
        peak_indices, properties = find_peaks(
            y_arr,
            height=height,
            # SciPy only reports prominences and widths when these are not None.
            prominence=0 if prominence is None else prominence,
            width=0 if width is None else width
        )

    except Exception as e:
        # Catch any unexpected errors from the find_peaks function
        raise SparcnyxProcessingError(
            step_name="Peak Detection",
            message=f"An unexpected error occurred during peak finding: {e}"
        ) from e

    # --- Result Formatting ---
    # Structure the output into a more usable format for the application (e.g., for a UI table).
    found_peaks = []
    for i in range(len(peak_indices)):
        index = peak_indices[i]
        peak_info = {
            'index': int(index),
            'x_position': x_arr[index],
            'height': y_arr[index], # The actual intensity at the peak's summit
            'prominence': properties['prominences'][i],
            # Note: SciPy calculates width at half the prominence height.
            'width': properties['widths'][i]
        }
        found_peaks.append(peak_info)

    return found_peaks
