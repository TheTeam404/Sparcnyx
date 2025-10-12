from typing import List, Literal, Union
import numpy as np
from scipy.signal import savgol_filter, medfilt
from scipy.ndimage import gaussian_filter1d
import pywt

# Assuming custom errors are defined as per the project structure
from core.errors import SparcnyxInvalidDataError, SparcnyxProcessingError

# Type alias for numeric arrays for enhanced readability
NumericArray = Union[np.ndarray, List[float]]


def savitzky_golay_smooth(y: NumericArray,
                          window_length: int,
                          polyorder: int) -> np.ndarray:
    """
    Applies a Savitzky-Golay filter to smooth the data.

    This filter fits a polynomial of a specified order to a window of data
    points and uses the evaluated polynomial to estimate the smoothed value at
    the center of the window. It is excellent at preserving the shape and
    height of spectral peaks better than simpler filters like a moving average.

    Args:
        y: The 1D array of y-values (intensity).
        window_length: The length of the filter window. Must be a positive odd integer.
        polyorder: The order of the polynomial used to fit the samples.
                   Must be less than window_length.

    Returns:
        A NumPy array containing the smoothed data.

    Raises:
        SparcnyxInvalidDataError: If window_length or polyorder are invalid.
        SparcnyxProcessingError: For errors during the filtering process.
    """
    # --- Input Validation and Preparation ---
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D array."
        )

    if not isinstance(window_length, int) or window_length <= 0 or window_length % 2 == 0:
        raise SparcnyxInvalidDataError(
            parameter="window_length", value=window_length, expected_range="Must be a positive odd integer."
        )

    if not isinstance(polyorder, int) or polyorder < 0:
        raise SparcnyxInvalidDataError(
            parameter="polyorder", value=polyorder, expected_range="Must be a non-negative integer."
        )

    if polyorder >= window_length:
        raise SparcnyxInvalidDataError(
            parameter="polyorder",
            message=f"Polyorder ({polyorder}) must be less than window_length ({window_length})."
        )
    
    if len(y_arr) < window_length:
        raise SparcnyxInvalidDataError(
            parameter="y",
            message=f"Input data length ({len(y_arr)}) cannot be smaller than the window_length ({window_length})."
        )


    # --- Core Algorithm ---
    try:
        smoothed_y = savgol_filter(y_arr, window_length, polyorder)
        return smoothed_y
    except ValueError as e:
        # SciPy's savgol_filter can raise ValueError for invalid combinations
        raise SparcnyxProcessingError(
            step_name="Savitzky-Golay Smoothing",
            message=f"An error occurred during filtering: {e}"
        ) from e


def moving_average_smooth(y: NumericArray, window_length: int) -> np.ndarray:
    """
    Applies a moving average (boxcar) filter to the data.

    This is a simple low-pass filter where each point is replaced by the
    average of its neighbors within a specified window. It's fast but can
    broaden peaks and reduce their height.

    Formula: ȳᵢ = (1 / (2m+1)) * Σ_{j=-m}^{m} y_{i+j}, where window_length = 2m+1.

    Args:
        y: The 1D array of y-values (intensity).
        window_length: The length of the filter window. Must be a positive odd integer.

    Returns:
        A NumPy array containing the smoothed data.

    Raises:
        SparcnyxInvalidDataError: If window_length is invalid.
    """
    # --- Input Validation and Preparation ---
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D array."
        )

    if not isinstance(window_length, int) or window_length <= 0 or window_length % 2 == 0:
        raise SparcnyxInvalidDataError(
            parameter="window_length", value=window_length, expected_range="Must be a positive odd integer."
        )

    if len(y_arr) < window_length:
        raise SparcnyxInvalidDataError(
            parameter="y",
            message=f"Input data length ({len(y_arr)}) cannot be smaller than the window_length ({window_length})."
        )

    # --- Core Algorithm ---
    # Using convolution is significantly faster than a manual loop for large arrays.
    # The 'valid' mode means the output is shorter, so we pad it to match input size.
    box = np.ones(window_length) / window_length
    smoothed_y_valid = np.convolve(y_arr, box, mode='valid')

    # Pad the result to match the original array length, replicating edge values.
    pad_size = (len(y_arr) - len(smoothed_y_valid)) // 2
    padded_smoothed_y = np.pad(smoothed_y_valid, (pad_size, len(y_arr) - len(smoothed_y_valid) - pad_size), mode='edge')
    
    return padded_smoothed_y


def median_smooth(y: NumericArray, window_length: int) -> np.ndarray:
    """
    Applies a median filter to the data.

    This filter replaces each data point with the median of its neighbors
    within a specified window. It is a non-linear filter that is particularly
    effective at removing impulse noise (spikes) while preserving edges.

    Formula: ȳᵢ = median(y_{i-m}, ..., y_{i+m}), where window_length = 2m+1.

    Args:
        y: The 1D array of y-values (intensity).
        window_length: The length of the filter window. Must be a positive odd integer.

    Returns:
        A NumPy array containing the smoothed data.

    Raises:
        SparcnyxInvalidDataError: If window_length is invalid.
    """
    # --- Input Validation and Preparation ---
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D array."
        )

    if not isinstance(window_length, int) or window_length <= 0 or window_length % 2 == 0:
        raise SparcnyxInvalidDataError(
            parameter="window_length", value=window_length, expected_range="Must be a positive odd integer."
        )

    if len(y_arr) < window_length:
        raise SparcnyxInvalidDataError(
            parameter="y",
            message=f"Input data length ({len(y_arr)}) cannot be smaller than the window_length ({window_length})."
        )
    # --- Core Algorithm ---
    return medfilt(y_arr, kernel_size=window_length)


def gaussian_smooth(y: NumericArray, sigma: float) -> np.ndarray:
    """
    Applies a 1D Gaussian filter to the data.

    This filter convolves the signal with a Gaussian function, which acts as
    a weighted average where points closer to the center have more influence.
    It produces a very smooth result with no ringing artifacts.

    Args:
        y: The 1D array of y-values (intensity).
        sigma: The standard deviation of the Gaussian kernel. A larger sigma
               results in more smoothing.

    Returns:
        A NumPy array containing the smoothed data.

    Raises:
        SparcnyxInvalidDataError: If sigma is invalid.
    """
    # --- Input Validation and Preparation ---
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D array."
        )
        
    if sigma < 0:
        raise SparcnyxInvalidDataError(
            parameter="sigma", value=sigma, expected_range="Must be non-negative."
        )

    # --- Core Algorithm ---
    return gaussian_filter1d(y_arr, sigma=sigma, mode='nearest')


def wavelet_denoise(y: NumericArray,
                      wavelet: str = 'sym8',
                      level: int = 4,
                      mode: Literal['soft', 'hard'] = 'soft') -> np.ndarray:
    """
    Denoises a signal using the Discrete Wavelet Transform (DWT).

    This powerful technique involves three steps:
    1. Decompose the signal into wavelet coefficients at different levels.
    2. Threshold the detail coefficients to remove noise. Noise is assumed
       to be represented by small coefficients, while important signal
       features are represented by large ones.
    3. Reconstruct the signal from the thresholded coefficients.

    Args:
        y: The 1D array of y-values (intensity).
        wavelet: The name of the mother wavelet (e.g., 'db4', 'sym8').
        level: The level of wavelet decomposition.
        mode: The thresholding mode, either 'soft' (shrinks coefficients
              towards zero) or 'hard' (sets small coefficients to zero).

    Returns:
        A NumPy array containing the denoised data.

    Raises:
        SparcnyxInvalidDataError: For invalid wavelet, level, or mode.
        SparcnyxProcessingError: For errors during the wavelet transform.
    """
    # --- Input Validation and Preparation ---
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D array."
        )

    if wavelet not in pywt.wavelist(kind='discrete'):
        raise SparcnyxInvalidDataError(
            parameter="wavelet", value=wavelet, expected_range="Not a valid discrete wavelet."
        )
    
    if mode not in ['soft', 'hard']:
        raise SparcnyxInvalidDataError(
            parameter="mode", value=mode, expected_range="Must be 'soft' or 'hard'."
        )

    max_level = pywt.dwt_max_level(len(y_arr), wavelet)
    if not isinstance(level, int) or level < 1 or level > max_level:
        raise SparcnyxInvalidDataError(
            parameter="level", value=level,
            expected_range=f"Level must be between 1 and the max of {max_level} for this data/wavelet."
        )

    # --- Core Algorithm ---
    try:
        # 1. Decompose the signal
        coeffs = pywt.wavedec(y_arr, wavelet, level=level)
        
        # 2. Estimate noise and calculate threshold
        # Noise is estimated from the Median Absolute Deviation (MAD) of the
        # finest detail coefficients (coeffs[-1]), which are most likely to
        # contain primarily noise.
        sigma_mad = np.median(np.abs(coeffs[-1] - np.median(coeffs[-1]))) / 0.6745
        
        # Use the Universal Threshold, a theoretically robust choice.
        threshold = sigma_mad * np.sqrt(2 * np.log(len(y_arr)))
        
        # 3. Apply thresholding to detail coefficients
        thresholded_coeffs = [coeffs[0]] # Keep approximation coefficients
        for detail_coeffs in coeffs[1:]:
            thresholded_coeffs.append(pywt.threshold(detail_coeffs, threshold, mode=mode))

        # 4. Reconstruct the signal
        denoised_y = pywt.waverec(thresholded_coeffs, wavelet)
        
        # Ensure output length matches input length
        original_len = len(y_arr)
        if len(denoised_y) > original_len:
            denoised_y = denoised_y[:original_len]
        elif len(denoised_y) < original_len:
            padding = np.full(original_len - len(denoised_y), denoised_y[-1])
            denoised_y = np.concatenate((denoised_y, padding))

        return denoised_y

    except ValueError as e:
        raise SparcnyxProcessingError(
            step_name="Wavelet Denoising",
            message=f"An error occurred during wavelet transform: {e}"
        ) from e