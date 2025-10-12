from typing import List, Optional, Tuple, Union
import numpy as np
from sklearn.linear_model import LinearRegression

# Assuming custom errors are defined as per the project structure
from core.errors import SparcnyxInvalidDataError, SparcnyxProcessingError

# Type alias for numeric arrays for enhanced readability
NumericArray = Union[np.ndarray, List[float]]


def min_max_scale(y: NumericArray,
                  feature_range: Tuple[float, float] = (0, 1)) -> np.ndarray:
    """
    Scales the spectral data to a given range [min, max].

    This is a common normalization technique that linearly transforms the data.
    The transformation is given by:
    X_scaled = X_std * (max - min) + min
    where X_std = (X - X.min) / (X.max - X.min)

    Args:
        y: The 1D array of y-values (intensity).
        feature_range: A tuple (min, max) defining the target range.

    Returns:
        A NumPy array containing the scaled data.

    Raises:
        SparcnyxInvalidDataError: If feature_range is invalid.
    """
    # --- Input Validation and Preparation ---
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D array."
        )

    if not isinstance(feature_range, tuple) or len(feature_range) != 2 or feature_range[0] >= feature_range[1]:
        raise SparcnyxInvalidDataError(
            parameter="feature_range", value=feature_range,
            expected_range="Must be a tuple of two numbers (min, max) where min < max."
        )

    # --- Core Algorithm ---
    y_min, y_max = y_arr.min(), y_arr.max()
    range_val = y_max - y_min

    # Handle the case of a flat spectrum to avoid division by zero
    if range_val < np.finfo(float).eps:
        # If all values are the same, scale to the minimum of the feature range
        return np.full_like(y_arr, feature_range[0])

    y_std = (y_arr - y_min) / range_val
    scaled_y = y_std * (feature_range[1] - feature_range[0]) + feature_range[0]
    return scaled_y


def vector_normalize(y: NumericArray) -> np.ndarray:
    """
    Normalizes the spectrum to have a unit L2 norm (Euclidean length of 1).

    This method is useful when the overall shape of the spectrum is more
    important than its absolute intensity.

    Formula: y_norm = y / ||y||₂ = y / sqrt(Σᵢ yᵢ²)

    Args:
        y: The 1D array of y-values (intensity).

    Returns:
        A NumPy array containing the vector-normalized data.
    """
    # --- Input Validation and Preparation ---
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D array."
        )

    # --- Core Algorithm ---
    norm = np.linalg.norm(y_arr)

    # Avoid division by zero for a zero-vector spectrum
    if norm < np.finfo(float).eps:
        return y_arr  # Return the zero vector as is

    return y_arr / norm


def area_normalize(y: NumericArray) -> np.ndarray:
    """
    Normalizes the spectrum so that the sum of its intensities equals 1.

    This is equivalent to normalizing to the L1 norm. It is often referred to
    as "normalizing to unit area" and is useful for preserving the relative
    proportions of peaks.

    Formula: y_norm = y / Σᵢ |yᵢ|

    Args:
        y: The 1D array of y-values (intensity).

    Returns:
        A NumPy array where the sum of absolute values is 1.
    """
    # --- Input Validation and Preparation ---
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D array."
        )

    # --- Core Algorithm ---
    total_area = np.sum(np.abs(y_arr))

    # Avoid division by zero for a zero-vector spectrum
    if total_area < np.finfo(float).eps:
        return y_arr  # Return the zero vector as is

    return y_arr / total_area


def standard_normal_variate(y: NumericArray) -> np.ndarray:
    """
    Applies Standard Normal Variate (SNV) transformation.

    SNV is a row-wise operation that centers each spectrum to a mean of zero
    and scales it to a standard deviation of one. It is very effective at
    removing multiplicative (scaling) and additive (offset) effects.

    Formula for each spectrum yᵢ: yᵢ_snv = (yᵢ - mean(yᵢ)) / std(yᵢ)

    Args:
        y: A 1D or 2D array of spectra. If 2D, shape is (n_samples, n_features),
           and SNV is applied to each row (sample).

    Returns:
        A NumPy array containing the SNV-transformed data.
    """
    # --- Input Validation and Preparation ---
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim not in [1, 2]:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D or 2D array."
        )

    # If input is 1D, reshape to 2D for consistent processing
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(1, -1)

    # --- Core Algorithm ---
    mean = y_arr.mean(axis=1, keepdims=True)
    std = y_arr.std(axis=1, keepdims=True)

    # Avoid division by zero for flat spectra
    std[std < np.finfo(float).eps] = 1.0

    snv_y = (y_arr - mean) / std
    
    # Return in original shape
    return snv_y.squeeze()


def multiplicative_scatter_correction(y: NumericArray,
                                      reference_spectrum: Optional[NumericArray] = None) -> np.ndarray:
    """
    Applies Multiplicative Scatter Correction (MSC).

    MSC is a powerful technique for correcting additive and multiplicative
    scatter effects in spectral data. It works by regressing each spectrum
    against a reference spectrum (often the mean of the dataset) to estimate
    the scatter.

    The model for each spectrum yᵢ is: yᵢ = aᵢ + bᵢ * y_ref + eᵢ
    The corrected spectrum is: yᵢ_msc = (yᵢ - aᵢ) / bᵢ

    Args:
        y: A 1D or 2D array of spectra. If 2D, shape is (n_samples, n_features).
           MSC is applied to each row (sample).
        reference_spectrum: The reference spectrum to use for regression.
                            If None, the mean of `y` will be calculated and used.
                            Must be a 1D array.

    Returns:
        A NumPy array containing the MSC-corrected data.

    Raises:
        SparcnyxInvalidDataError: If inputs have mismatched shapes.
        SparcnyxProcessingError: If linear regression fails.
    """
    # --- Input Validation and Preparation ---
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim not in [1, 2]:
        raise SparcnyxInvalidDataError(
            parameter="y", value=f"shape {y_arr.shape}", expected_range="Input must be a 1D or 2D array."
        )

    # If input is 1D, reshape to 2D for consistent processing
    is_1d = y_arr.ndim == 1
    if is_1d:
        y_arr = y_arr.reshape(1, -1)

    # Determine the reference spectrum
    if reference_spectrum is None:
        if y_arr.shape[0] < 2:
            # Cannot compute a meaningful mean from a single spectrum.
            # In this case, MSC has no effect.
            return y.copy()
        ref = y_arr.mean(axis=0)
    else:
        ref = np.asarray(reference_spectrum, dtype=np.float64)
        if ref.ndim != 1:
            raise SparcnyxInvalidDataError(
                parameter="reference_spectrum", value=f"shape {ref.shape}",
                expected_range="Must be a 1D array."
            )
        if ref.shape[0] != y_arr.shape[1]:
            raise SparcnyxInvalidDataError(
                message=f"Reference spectrum length ({ref.shape[0]}) must match "
                        f"data feature length ({y_arr.shape[1]})."
            )

    # --- Core Algorithm ---
    msc_y = np.zeros_like(y_arr)
    try:
        # Reshape reference for scikit-learn
        ref_reshaped = ref.reshape(-1, 1)

        for i in range(y_arr.shape[0]):
            spectrum = y_arr[i, :]
            
            # Perform linear regression: spectrum = b * ref + a
            reg = LinearRegression()
            reg.fit(ref_reshaped, spectrum)
            
            b = reg.coef_[0]  # slope
            a = reg.intercept_ # intercept

            # Avoid division by a very small or zero slope
            if abs(b) < np.finfo(float).eps:
                # If slope is near zero, correction is unstable.
                # Revert to a simple mean-centering.
                msc_y[i, :] = spectrum - spectrum.mean()
            else:
                msc_y[i, :] = (spectrum - a) / b
    
    except Exception as e:
        raise SparcnyxProcessingError(
            step_name="Multiplicative Scatter Correction",
            message=f"An unexpected error occurred during MSC linear regression: {e}"
        ) from e
     # Return in original shape
    return msc_y.squeeze() if is_1d else msc_y
