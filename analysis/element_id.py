"""
Elemental Identification through Database Matching.

This module provides the core functionality for identifying chemical elements
by matching the center wavelengths of fitted peaks against known atomic and
ionic emission lines from spectral databases (e.g., NIST LIBS Database).

The primary function, `match_peaks_to_database`, employs an efficient,
performance-oriented search algorithm to handle potentially large databases
and deliver fast, accurate results for the user.
"""

from typing import Dict, List, TypedDict, Union
import numpy as np

# Assuming project structure for imports
from core.errors import SparcnyxInvalidDataError

# --- Type Definitions for Clarity and Maintainability ---

class FittedPeak(TypedDict):
    """
    Represents the essential data from a single fitted peak required for matching.
    This structure standardizes the input from the fitting results.
    """
    center: float
    amplitude: float
    # Other potential keys from fit results are ignored for matching.

class DatabaseLine(TypedDict):
    """
    Represents a single emission line from a spectral database (NIST or custom).
    """
    wavelength: float
    element: str
    ionization_state: str
    # Other database fields (e.g., relative intensity) can be included.

class MatchResult(TypedDict):
    """
    Represents a single successful match between a fitted peak and a database line.
    """
    # Information from the database line
    db_wavelength: float
    element: str
    ionization_state: str
    # The discrepancy between the fitted peak and the database line
    delta_wavelength: float


# Type alias for the final output structure
MatchOutput = Dict[float, List[MatchResult]]


def match_peaks_to_database(
    fitted_peaks: List[FittedPeak],
    database_lines: List[DatabaseLine],
    tolerance: float
) -> MatchOutput:
    """
    Matches fitted peak centers against a database of spectral lines.

    This function uses an efficient binary search approach (`np.searchsorted`)
    after sorting the database, making it significantly faster than a naive
    nested-loop comparison, especially for large databases.

    Args:
        fitted_peaks: A list of FittedPeak dictionaries, each containing at least
                      a 'center' key with the peak's center wavelength.
        database_lines: A list of DatabaseLine dictionaries from a source like
                        NIST or a custom CSV.
        tolerance: The wavelength tolerance (in the same units as the peak centers
                   and database wavelengths) for considering a match. A peak at
                   `center` will match a line at `wl` if `center - tol <= wl <= center + tol`.

    Returns:
        A dictionary where:
        - Keys are the center wavelengths of the input `fitted_peaks`.
        - Values are lists of `MatchResult` dictionaries. The list will be
          empty if no matches were found for that peak.

    Raises:
        SparcnyxInvalidDataError: If the tolerance is not a positive number.
    """
    # --- Input Validation ---
    if not isinstance(tolerance, (int, float)) or tolerance <= 0:
        raise SparcnyxInvalidDataError(
            parameter="tolerance",
            value=tolerance,
            expected_range="Tolerance must be a positive number."
        )

    if not fitted_peaks or not database_lines:
        return {} # Nothing to do if either list is empty

    # --- Preparation for Efficient Search ---
    # Convert database to a structured NumPy array for faster access and sorting
    db_dtype = [('wavelength', 'f8'), ('element', 'U10'), ('ionization_state', 'U10')]
    db_array = np.array([(line['wavelength'], line.get('element', 'N/A'), line.get('ionization_state', 'N/A'))
                         for line in database_lines], dtype=db_dtype)

    # Sort the database by wavelength. This is the crucial step for performance.
    db_array.sort(order='wavelength')
    db_wavelengths = db_array['wavelength']
    
    # Extract peak centers into a NumPy array for vectorized operations
    peak_centers = np.array([peak['center'] for peak in fitted_peaks])

    # --- High-Performance Search using Binary Search ---
    # Find the indices where the lower and upper bounds of our search windows
    # would be inserted into the sorted database wavelengths.
    # `searchsorted` is highly optimized.
    lower_indices = np.searchsorted(db_wavelengths, peak_centers - tolerance, side='left')
    upper_indices = np.searchsorted(db_wavelengths, peak_centers + tolerance, side='right')

    # --- Collate Results ---
    all_matches: MatchOutput = {peak['center']: [] for peak in fitted_peaks}

    for i, peak in enumerate(fitted_peaks):
        # The slice [lower_indices[i]:upper_indices[i]] contains all potential
        # database matches for the current peak.
        potential_matches = db_array[lower_indices[i]:upper_indices[i]]

        if potential_matches.size == 0:
            continue # No matches found in this range

        peak_center = peak['center']
        for match_line in potential_matches:
            # Create a structured result for each valid match
            match_result: MatchResult = {
                'db_wavelength': match_line['wavelength'],
                'element': match_line['element'],
                'ionization_state': match_line['ionization_state'],
                'delta_wavelength': peak_center - match_line['wavelength']
            }
            all_matches[peak_center].append(match_result)

    return all_matches