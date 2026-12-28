from typing import List, Optional, Tuple, Union
import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import spsolve
from pywt import wavedec, waverec, wavelist, dwt_max_level

# Assuming custom errors are defined as per the project structure
from core.errors import SparcnyxInvalidDataError, SparcnyxProcessingError

# Type alias for numeric arrays for enhanced readability and maintainability
NumericArray = Union[np.ndarray, List[float]]


def als_baseline(y: NumericArray,
                 lam: float = 1e6,
                 p: float = 0.05,
                 niter: int = 10) -> np.ndarray:
    """
    Calculates a baseline using the Asymmetric Least Squares (ALS) algorithm.

    This method, proposed by Eilers and Boelens, iteratively fits a smoothed
    baseline to the signal. It penalizes points where the signal is above the
    baseline more than points below it, causing the baseline to "stick" to the
    lower envelope of the spectrum.

    The objective function minimized is:
    Σᵢ wᵢ(yᵢ - zᵢ)² + λ Σᵢ (Δ²zᵢ)²
    where `wᵢ` is asymmetric: `p` if yᵢ > zᵢ and `1-p` if yᵢ ≤ zᵢ.

    Args:
        y: The input 1D spectral data (intensity values).
        lam: The smoothness parameter (lambda). A higher value results in a
             smoother baseline. Typically 10² to 10⁹.
        p: The asymmetry parameter. A lower value gives more weight to points
           below the baseline. Typically 0.001 to 0.1.
        niter: The number of iterations to perform. Typically 5 to 15.

    Returns:
        A NumPy array representing the calculated baseline, with the same
        shape as the input `y`.

    Raises:
        SparcnyxInvalidDataError: If input parameters are invalid.
        SparcnyxProcessingError: If the underlying linear algebra solver fails.
    """
    # --- Input Validation and Preparation ---
    if not isinstance(y, (list, np.ndarray)):
        raise SparcnyxInvalidDataError(
            parameter="y", value=type(y), expected_range="Must be a list or NumPy array."
        )
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D array."
        )

    if not (0 < p < 1):
        raise SparcnyxInvalidDataError(
            parameter="p", value=p, expected_range="Asymmetry parameter 'p' must be between 0 and 1."
        )
    if lam <= 0:
        raise SparcnyxInvalidDataError(
            parameter="lam", value=lam, expected_range="Smoothness parameter 'lam' must be positive."
        )
    if niter <= 0:
        raise SparcnyxInvalidDataError(
            parameter="niter", value=niter, expected_range="Number of iterations 'niter' must be positive."
        )

    L = len(y_arr)
    if L < 3:
        # Not enough points to compute a second-order difference
        return np.zeros_like(y_arr)

    # --- Core Algorithm ---
    try:
        # Create the second-order difference matrix D. This is a sparse matrix
        # for maximum efficiency, crucial for large spectra.
        D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(L - 2, L), format='csc')
        D_T_D = D.T @ D

        # Initialize weights for the first iteration
        w = np.ones(L)
        
        # Pre-calculate the constant part of the solver matrix
        solver_matrix_const = lam * D_T_D

        for _ in range(niter):
            W = sparse.diags(w, 0, shape=(L, L), format='csc')
            
            # Solve the sparse linear system: (W + λ * DᵀD)z = Wy
            # This is the most computationally intensive step.
            solver_matrix = W + solver_matrix_const
            z = spsolve(solver_matrix, W @ y_arr)

            # Update weights asymmetrically based on the residual
            w = np.where(y_arr > z, p, 1 - p)

        return z

    except np.linalg.LinAlgError as e:
        raise SparcnyxProcessingError(
            step_name="ALS Baseline Correction",
            message="Linear algebra solver failed. This may be due to ill-conditioned input data."
        ) from e
    except Exception as e:
        # Catch any other unexpected errors during processing
        raise SparcnyxProcessingError(
            step_name="ALS Baseline Correction",
            message=f"An unexpected error occurred during ALS calculation: {e}"
        ) from e


def polynomial_baseline(x: NumericArray,
                        y: NumericArray,
                        order: int,
                        roi: Optional[List[Tuple[float, float]]] = None) -> np.ndarray:
    """
    Calculates a baseline by fitting a polynomial to specified regions.

    This method is effective when the baseline can be approximated by a
    low-order polynomial and there are clear regions in the spectrum that
    are known to contain only baseline and no peaks.

    The objective function minimized over the ROI is:
    SSR = Σ_{i ∈ ROI} (yᵢ - P(xᵢ))²
    where P(xᵢ) is a polynomial of the given order.

    Args:
        x: The 1D array of x-values (e.g., wavelength, Raman shift).
        y: The 1D array of y-values (intensity).
        order: The order of the polynomial to fit.
        roi: A list of (start, end) tuples defining the regions of interest
             on the x-axis to be used for the fit. If None, the entire
             spectrum is used, which is generally not recommended for baseline
             correction.

    Returns:
        A NumPy array representing the polynomial baseline evaluated across the
        entire range of `x`.

    Raises:
        SparcnyxInvalidDataError: If inputs are invalid or ROI is empty.
        SparcnyxProcessingError: If the polynomial fit fails to converge.
    """
    # --- Input Validation and Preparation ---
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if x_arr.shape != y_arr.shape or x_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            parameter="x/y arrays", message="Inputs 'x' and 'y' must be 1D arrays of the same shape."
        )
    if order < 0:
        raise SparcnyxInvalidDataError(
            parameter="order", value=order, expected_range="Polynomial order must be non-negative."
        )

    # --- ROI Masking ---
    if roi:
        mask = np.zeros_like(x_arr, dtype=bool)
        for start, end in roi:
            mask |= (x_arr >= start) & (x_arr <= end)
        
        x_fit = x_arr[mask]
        y_fit = y_arr[mask]

        if len(x_fit) <= order:
            raise SparcnyxInvalidDataError(
                parameter="roi",
                message="The number of data points within the ROI must be greater than the polynomial order."
            )
    else:
        # Use the entire spectrum if no ROI is provided
        x_fit = x_arr
        y_fit = y_arr

    # --- Core Algorithm ---
    try:
        # Fit the polynomial to the selected data points
        coeffs = np.polyfit(x_fit, y_fit, order)

        # Evaluate the polynomial over the *entire* original x-axis
        # to get the full baseline.
        baseline = np.polyval(coeffs, x_arr)
        return baseline

    except (np.linalg.LinAlgError, ValueError) as e:
        # Catches errors from polyfit, e.g., singular matrix
        raise SparcnyxProcessingError(
            step_name="Polynomial Baseline Correction",
            message="Polynomial fit failed. Check the selected ROI and data quality."
        ) from e


def wavelet_baseline(y: NumericArray,
                     wavelet: str = 'sym8',
                     level: int = 8) -> np.ndarray:
    """
    Estimates the baseline using the Discrete Wavelet Transform (DWT).

    This method decomposes the signal into different frequency components.
    The baseline is assumed to be represented by the lowest-frequency
    components (the final approximation coefficients). The baseline is
    reconstructed using only these coefficients, effectively filtering out
    high-frequency noise and spectral peaks.

    Args:
        y: The 1D spectral data (intensity values).
        wavelet: The name of the mother wavelet to use (e.g., 'db4', 'sym8').
                 Must be a valid wavelet from the `pywt` library.
        level: The level of wavelet decomposition to perform.

    Returns:
        A NumPy array representing the calculated baseline.

    Raises:
        SparcnyxInvalidDataError: If the selected wavelet is invalid or the
                                  decomposition level is inappropriate.
        SparcnyxProcessingError: For errors during the wavelet transform.
    """
    # --- Input Validation and Preparation ---
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D array."
        )

    if wavelet not in wavelist(kind='discrete'):
        raise SparcnyxInvalidDataError(
            parameter="wavelet", value=wavelet, expected_range="Not a valid discrete wavelet."
        )

    max_level = dwt_max_level(len(y_arr), wavelet)
    if level > max_level or level < 1:
        raise SparcnyxInvalidDataError(
            parameter="level", value=level,
            expected_range=f"Level must be between 1 and the max of {max_level} for this data/wavelet."
        )

    # --- Core Algorithm ---
    try:
        # Decompose the signal into approximation and detail coefficients
        coeffs = wavedec(y_arr, wavelet, level=level)

        # Reconstruct the signal using only the approximation coefficients (coeffs[0])
        # by setting all detail coefficients to zero. This isolates the low-frequency baseline.
        # Create a list of zero arrays with the same shape as the detail coeffs.
        reconstruction_coeffs = [coeffs[0]] + [np.zeros_like(d) for d in coeffs[1:]]
        
        baseline = waverec(reconstruction_coeffs, wavelet)

        # The reconstructed signal length may differ slightly from the original due to
        # boundary effects of the DWT. We must truncate or pad to match.
        original_len = len(y_arr)
        if len(baseline) > original_len:
            baseline = baseline[:original_len]
        elif len(baseline) < original_len:
            # This is less common but possible; pad with the last value
            padding = np.full(original_len - len(baseline), baseline[-1])
            baseline = np.concatenate((baseline, padding))
            
        return baseline

    except ValueError as e:
        # pywt often raises ValueError for invalid parameters
        raise SparcnyxProcessingError(
            step_name="Wavelet Baseline Correction",
            message=f"An error occurred during wavelet transform: {e}"
        ) from e