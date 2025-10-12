import numpy as np
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
from typing import Union, Tuple, Optional, List

# Type alias for common numerical array types
NumericArray = Union[np.ndarray, List[float]]

def calculate_fwhm(x: NumericArray, y: NumericArray, peak_x: float) -> Optional[float]:
    """
    Calculates the Full Width at Half Maximum (FWHM) for a peak.

    This function interpolates the data to find the exact points at half maximum
    around a given peak center. It assumes a single, well-defined peak in the
    vicinity of `peak_x`.

    Args:
        x (NumericArray): Array of x-axis values (e.g., wavelength).
        y (NumericArray): Array of y-axis values (e.g., intensity).
        peak_x (float): The x-coordinate of the peak maximum.

    Returns:
        Optional[float]: The FWHM value, or None if FWHM cannot be determined.
    """
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)

    if len(x_arr) != len(y_arr) or len(x_arr) < 3:
        return None

    # Find the peak index
    peak_idx = np.argmin(np.abs(x_arr - peak_x))
    peak_intensity = y_arr[peak_idx]
    half_max = peak_intensity / 2.0

    # Ensure the peak is reasonably high to avoid issues with noise/baseline
    if peak_intensity <= 0:
        return None

    # Interpolate the data
    interp_func = interp1d(y_arr, x_arr, kind='linear', bounds_error=False, fill_value="extrapolate")

    # Find points on the left side where intensity drops to half_max
    # Search backwards from peak_idx
    left_indices = np.where(y_arr[:peak_idx] <= half_max)[0]
    x_left = None
    if left_indices.size > 0:
        # Find the last point on the left where y <= half_max
        # Or, more robustly, find where it crosses half_max
        # We need points around the crossing
        idx_cross_left = np.where(y_arr[:peak_idx] > half_max)[0]
        if idx_cross_left.size > 0:
            left_side_peak_idx = idx_cross_left[-1] # Closest index to peak on left side where y > half_max
            if left_side_peak_idx + 1 < peak_idx: # Ensure there's a point beyond it
                # Interpolate between y_arr[left_side_peak_idx] and y_arr[left_side_peak_idx + 1]
                x_values_for_interp_left = x_arr[left_side_peak_idx:left_side_peak_idx+2]
                y_values_for_interp_left = y_arr[left_side_peak_idx:left_side_peak_idx+2]
                if len(y_values_for_interp_left) == 2 and (y_values_for_interp_left[0] <= half_max < y_values_for_interp_left[1] or y_values_for_interp_left[1] <= half_max < y_values_for_interp_left[0]):
                     # Simple linear interpolation for crossing point
                    x_left = np.interp(half_max, y_values_for_interp_left, x_values_for_interp_left)
                elif y_values_for_interp_left[0] > half_max and y_values_for_interp_left[1] <= half_max:
                    x_left = np.interp(half_max, y_values_for_interp_left[::-1], x_values_for_interp_left[::-1])
        if x_left is None: # Fallback if interpolation failed or no clear crossing
            # Find the closest point to half_max below the peak_idx
            idx_below = np.where(y_arr[:peak_idx] <= half_max)[0]
            if idx_below.size > 0:
                x_left = x_arr[idx_below[-1]] # Take the last one before peak_idx
    
    # Find points on the right side where intensity drops to half_max
    # Search forwards from peak_idx
    right_indices = np.where(y_arr[peak_idx:] <= half_max)[0] + peak_idx
    x_right = None
    if right_indices.size > 0:
        # Find the first point on the right where y <= half_max
        idx_cross_right = np.where(y_arr[peak_idx:] > half_max)[0] + peak_idx
        if idx_cross_right.size > 0:
            right_side_peak_idx = idx_cross_right[0] # Closest index to peak on right side where y > half_max
            if right_side_peak_idx > 0:
                # Interpolate between y_arr[right_side_peak_idx - 1] and y_arr[right_side_peak_idx]
                x_values_for_interp_right = x_arr[right_side_peak_idx-1:right_side_peak_idx+1]
                y_values_for_interp_right = y_arr[right_side_peak_idx-1:right_side_peak_idx+1]
                if len(y_values_for_interp_right) == 2 and (y_values_for_interp_right[0] > half_max >= y_values_for_interp_right[1] or y_values_for_interp_right[1] > half_max >= y_values_for_interp_right[0]):
                    x_right = np.interp(half_max, y_values_for_interp_right, x_values_for_interp_right)
                elif y_values_for_interp_right[0] <= half_max and y_values_for_interp_right[1] > half_max:
                     x_right = np.interp(half_max, y_values_for_interp_right[::-1], x_values_for_interp_right[::-1])
        if x_right is None: # Fallback
            # Find the closest point to half_max above the peak_idx
            idx_below = np.where(y_arr[peak_idx:] <= half_max)[0] + peak_idx
            if idx_below.size > 0:
                x_right = x_arr[idx_below[0]] # Take the first one after peak_idx


    if x_left is not None and x_right is not None:
        return x_right - x_left
    else:
        return None

def calculate_snr(y: NumericArray, noise_region: Optional[Tuple[int, int]] = None) -> float:
    """
    Calculates the Signal-to-Noise Ratio (SNR) of a spectrum.

    If `noise_region` is provided, noise is estimated from that region.
    Otherwise, noise is estimated as the standard deviation of the lowest 10%
    of intensity values in the spectrum, assuming these represent baseline noise.

    Args:
        y (NumericArray): Array of intensity values.
        noise_region (Optional[Tuple[int, int]]): A tuple (start_index, end_index)
                                                   specifying the region to estimate noise from.

    Returns:
        float: The calculated SNR. Returns 0.0 if unable to calculate.
    """
    y_arr = np.asarray(y)
    if y_arr.size == 0:
        return 0.0

    signal_amplitude = np.max(y_arr) - np.min(y_arr) # Simple definition: peak-to-peak signal

    if signal_amplitude <= 0:
        return 0.0

    noise_std = 0.0
    if noise_region and noise_region[0] < noise_region[1] and \
       noise_region[0] >= 0 and noise_region[1] <= y_arr.size:
        noise_section = y_arr[noise_region[0]:noise_region[1]]
        if noise_section.size > 1:
            noise_std = np.std(noise_section)
    else:
        # Default noise estimation: std dev of the lowest 10% of intensity values
        sorted_intensities = np.sort(y_arr)
        noise_sample_size = max(2, int(y_arr.size * 0.1))
        noise_section = sorted_intensities[:noise_sample_size]
        if noise_section.size > 1:
            noise_std = np.std(noise_section)

    if noise_std == 0:
        return 0.0 # Cannot calculate SNR if no noise or uniform signal

    return signal_amplitude / noise_std


def calculate_baseline_flatness(y: NumericArray) -> float:
    """
    Calculates a metric for baseline flatness. Lower values indicate a flatter baseline.

    This function uses the standard deviation of the first derivative of the signal
    as a proxy for flatness. A perfectly flat line would have a derivative of zero,
    and thus a standard deviation of zero.

    Args:
        y (NumericArray): Array of intensity values (presumably baseline-corrected).

    Returns:
        float: A measure of baseline flatness (standard deviation of the first derivative).
               Returns 0.0 if the array is too short.
    """
    y_arr = np.asarray(y)
    if y_arr.size < 2:
        return 0.0
    first_derivative = np.diff(y_arr)
    return np.std(first_derivative)


def calculate_r_squared(y_true: NumericArray, y_pred: NumericArray) -> float:
    """
    Calculates the R-squared (coefficient of determination) value.

    Args:
        y_true (NumericArray): Array of true (observed) y-values.
        y_pred (NumericArray): Array of predicted (fitted) y-values.

    Returns:
        float: The R-squared value. Returns 0.0 if y_true is constant.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    if y_true_arr.shape != y_pred_arr.shape or y_true_arr.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of the same shape.")

    ss_total = np.sum((y_true_arr - np.mean(y_true_arr)) ** 2)
    if ss_total == 0:
        return 0.0  # Cannot calculate R-squared if true values are constant

    ss_residual = np.sum((y_true_arr - y_pred_arr) ** 2)
    return 1 - (ss_residual / ss_total)


def calculate_reduced_chi_squared(y_true: NumericArray, y_pred: NumericArray,
                                  errors: NumericArray, num_params: int) -> float:
    """
    Calculates the Reduced Chi-Squared (χ²ν) statistic.

    χ²ν = (1 / degrees of freedom) * Σ [ (y_true_i - y_pred_i)^2 / error_i^2 ]
    Degrees of freedom (ν) = N - P, where N is the number of data points
    and P is the number of fitted parameters.

    Args:
        y_true (NumericArray): Array of true (observed) y-values.
        y_pred (NumericArray): Array of predicted (fitted) y-values.
        errors (NumericArray): Array of uncertainties (standard deviations) for each y_true point.
                               Must be non-zero.
        num_params (int): The number of parameters in the fitting model.

    Returns:
        float: The Reduced Chi-Squared value.
               Returns infinity if degrees of freedom is <= 0 or errors contain zero.

    Raises:
        ValueError: If array shapes do not match or errors contain non-positive values.
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    errors_arr = np.asarray(errors)

    if not (y_true_arr.shape == y_pred_arr.shape == errors_arr.shape):
        raise ValueError("y_true, y_pred, and errors must be arrays of the same shape.")
    if y_true_arr.size == 0:
        raise ValueError("Input arrays cannot be empty.")
    if np.any(errors_arr <= 0):
        raise ValueError("Uncertainties (errors) must be positive.")

    N = y_true_arr.size
    nu = N - num_params # Degrees of freedom

    if nu <= 0:
        # Cannot calculate reduced chi-squared if degrees of freedom is non-positive
        # This implies too many parameters for the number of data points
        return np.inf

    chi_squared = np.sum(((y_true_arr - y_pred_arr) ** 2) / (errors_arr ** 2))
    return chi_squared / nu


def estimate_noise_floor(y: NumericArray, percentile: float = 10.0) -> float:
    """
    Estimates the noise floor of a spectrum by taking the standard deviation
    of the lowest percentile of intensity values.

    Args:
        y (NumericArray): Array of intensity values.
        percentile (float): The percentile of data points to consider for noise estimation (e.g., 10 for lowest 10%).

    Returns:
        float: The estimated standard deviation of the noise floor. Returns 0 if array is too short.
    """
    y_arr = np.asarray(y)
    if y_arr.size < 2:
        return 0.0

    sorted_y = np.sort(y_arr)
    num_points_for_noise = max(2, int(len(sorted_y) * (percentile / 100.0)))
    noise_region = sorted_y[:num_points_for_noise]

    return np.std(noise_region)


def poisson_error_estimate(intensity: NumericArray, quantum_yield: float = 1.0) -> NumericArray:
    """
    Estimates Poissonian (shot noise) error for intensity values.

    Poisson noise assumes that the standard deviation is the square root of the signal.
    For spectroscopic detectors, this often needs to be scaled by a quantum yield (or detection efficiency)
    if the intensity values are not directly proportional to photon counts.

    Args:
        intensity (NumericArray): Array of intensity values. Must be non-negative.
        quantum_yield (float): Factor to convert intensity to effective photon counts.
                               e.g., if intensity is in arbitrary units, but quantum yield is 0.5,
                               then `effective_counts = intensity / quantum_yield`.
                               Error is sqrt(effective_counts) * sqrt(quantum_yield).
                               If quantum_yield = 1, error = sqrt(intensity).

    Returns:
        NumericArray: Array of estimated errors (standard deviations).

    Raises:
        ValueError: If intensity values are negative.
    """
    intensity_arr = np.asarray(intensity)
    if np.any(intensity_arr < 0):
        raise ValueError("Intensity values for Poisson error estimation must be non-negative.")
    if quantum_yield <= 0:
        raise ValueError("Quantum yield must be positive.")

    # Convert intensity to effective counts. If intensity is already counts, quantum_yield=1.
    effective_counts = intensity_arr / quantum_yield
    
    # The standard deviation of Poisson noise is sqrt(N) where N is the number of counts.
    # If the measurement itself has been scaled by quantum_yield (e.g., N * QE),
    # then the error in the scaled measurement is sqrt(N * QE) = sqrt(Intensity * QE).
    # Or more rigorously, if S = QE * N, then sigma_S = QE * sqrt(N) = QE * sqrt(S / QE) = sqrt(S * QE)
    # So, error_intensity = sqrt(intensity_arr * quantum_yield)
    # We add a small epsilon to avoid sqrt(0) issues for zero intensity.
    return np.sqrt(np.maximum(intensity_arr, 1e-9) * quantum_yield)


def calculate_aic(n_data: int, n_params: int, ss_residual: float) -> float:
    """
    Calculates the Akaike Information Criterion (AIC).

    AIC = 2*k - 2*ln(L), where L is the maximum likelihood.
    For least squares with normally distributed errors, -2*ln(L) is proportional
    to N * ln(SS_residual / N).

    Args:
        n_data (int): Number of data points.
        n_params (int): Number of fitted parameters.
        ss_residual (float): Sum of squared residuals.

    Returns:
        float: The AIC value.
    """
    if n_data <= 0 or n_params <= 0:
        return np.inf
    if ss_residual <= 0:
        return -np.inf # Or a very large negative number, indicates perfect fit (unlikely)
    
    # Often approximated as N * log(RSS/N) + 2P or N * log(RSS) + 2P
    # Here, using the common form for small sample sizes or general curve fitting:
    # AIC = 2 * k + N * ln(RSS / N) + constant (constant is often ignored for comparison)
    # A more general form is 2k - 2ln(L_hat) where L_hat is maximized likelihood.
    # For OLS, this becomes N * log(RSS/N) + 2K, with the constant often ignored.
    # Using the standard form from many packages: 2 * num_params + n_data * log(ss_residual / n_data)
    # Or, if we want to be more comparable with systems that might output like -2*ln(L),
    # A simpler form for comparing models from least squares is often just RSS + 2*P.
    # However, N*log(RSS/N) + 2*P is more common for statistical models.
    # Let's use a robust form for comparison:
    return 2 * n_params + n_data * np.log(ss_residual / n_data) if n_data > 0 else np.inf


def calculate_bic(n_data: int, n_params: int, ss_residual: float) -> float:
    """
    Calculates the Bayesian Information Criterion (BIC).

    BIC = k*ln(N) - 2*ln(L)
    For least squares with normally distributed errors, this is approximated as
    N * ln(SS_residual / N) + k * ln(N).

    Args:
        n_data (int): Number of data points.
        n_params (int): Number of fitted parameters.
        ss_residual (float): Sum of squared residuals.

    Returns:
        float: The BIC value.
    """
    if n_data <= 0 or n_params <= 0:
        return np.inf
    if ss_residual <= 0:
        return -np.inf # Or a very large negative number
        
    return n_params * np.log(n_data) + n_data * np.log(ss_residual / n_data) if n_data > 0 else np.inf


# Example Usage for testing purposes
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    print("--- Testing math_utils.py ---")

    # Example 1: FWHM Calculation
    x_fwhm = np.linspace(0, 10, 1000)
    # Create a Gaussian peak
    y_gaussian = 100 * np.exp(-((x_fwhm - 5)**2) / (2 * 1**2)) + 5 # Peak at 5, sigma=1, amplitude=100, baseline=5
    fwhm = calculate_fwhm(x_fwhm, y_gaussian, 5)
    print(f"\nGaussian FWHM (expected ~2.355 * sigma): {fwhm:.4f} (expected ~2.355)")
    assert np.isclose(fwhm, 2 * np.sqrt(2 * np.log(2)) * 1, rtol=0.01) # FWHM for Gaussian = 2*sqrt(2ln2)*sigma

    # Example 2: SNR Calculation
    y_signal = np.sin(np.linspace(0, 10, 100)) + 5 # Signal component
    y_noise = np.random.normal(0, 0.5, 100)       # Noise component
    y_total = y_signal + y_noise
    snr = calculate_snr(y_total)
    print(f"Calculated SNR: {snr:.2f}")

    # Example 3: Baseline Flatness
    y_flat_baseline = np.ones(100) * 10 + np.random.normal(0, 0.1, 100)
    y_sloping_baseline = np.linspace(0, 5, 100) + np.random.normal(0, 0.1, 100)
    flatness_flat = calculate_baseline_flatness(y_flat_baseline)
    flatness_sloping = calculate_baseline_flatness(y_sloping_baseline)
    print(f"Baseline flatness (flat): {flatness_flat:.4f}")
    print(f"Baseline flatness (sloping): {flatness_sloping:.4f}")
    assert flatness_sloping > flatness_flat

    # Example 4: R-squared Calculation
    y_true = np.array([1, 2, 3, 4, 5])
    y_pred_perfect = np.array([1, 2, 3, 4, 5])
    y_pred_bad = np.array([0, 1, 2, 3, 6])
    r2_perfect = calculate_r_squared(y_true, y_pred_perfect)
    r2_bad = calculate_r_squared(y_true, y_pred_bad)
    print(f"R-squared (perfect fit): {r2_perfect:.2f}")
    print(f"R-squared (bad fit): {r2_bad:.2f}")
    assert np.isclose(r2_perfect, 1.0)
    assert r2_bad < 1.0

    # Example 5: Reduced Chi-Squared, AIC, BIC
    np.random.seed(42)
    x_fit = np.linspace(0, 10, 50)
    true_slope = 2.0
    true_intercept = 1.0
    # True values with some random noise
    y_true_fit = true_slope * x_fit + true_intercept + np.random.normal(0, 0.5, len(x_fit))
    # Fit approximation (a bit off to show non-perfect fit)
    y_pred_fit = 1.9 * x_fit + 1.2

    # Assume errors are constant for simplicity, or estimate from noise
    errors_fit = np.ones_like(y_true_fit) * estimate_noise_floor(y_true_fit)
    if np.any(errors_fit <= 0): # Fallback for very flat data
        errors_fit = np.ones_like(y_true_fit) * 0.1

    num_params_fit = 2 # slope and intercept
    chi2_nu = calculate_reduced_chi_squared(y_true_fit, y_pred_fit, errors_fit, num_params_fit)
    print(f"Reduced Chi-Squared: {chi2_nu:.4f}")

    ss_residual_fit = np.sum((y_true_fit - y_pred_fit) ** 2)
    aic_val = calculate_aic(len(y_true_fit), num_params_fit, ss_residual_fit)
    bic_val = calculate_bic(len(y_true_fit), num_params_fit, ss_residual_fit)
    print(f"AIC: {aic_val:.4f}")
    print(f"BIC: {bic_val:.4f}")

    # Example 6: Poisson Error
    y_intensity = np.array([100, 10, 0, 50.5])
    errors_poisson = poisson_error_estimate(y_intensity, quantum_yield=0.8)
    print(f"Poisson errors for {y_intensity}: {errors_poisson}")
    assert np.allclose(errors_poisson, np.sqrt(y_intensity * 0.8))

    # Plotting for visual check (FWHM)
    plt.figure(figsize=(10, 6))
    plt.plot(x_fwhm, y_gaussian, label='Gaussian Peak')
    peak_y = np.max(y_gaussian)
    half_max_val = peak_y / 2
    plt.axhline(half_max_val, color='r', linestyle='--', label=f'Half Max ({half_max_val:.2f})')
    
    # Manually find the crossing points for visual verification of FWHM
    if fwhm is not None and peak_x is not None:
        peak_idx = np.argmin(np.abs(x_fwhm - peak_x))
        y_peak_val = y_gaussian[peak_idx]

        # Find points on left of peak where y crosses half_max
        left_cross_idx = np.where((y_gaussian[:peak_idx] > half_max_val) & (y_gaussian[1:peak_idx+1] <= half_max_val))[0]
        if left_cross_idx.size > 0:
            x_left_plot = np.interp(half_max_val, y_gaussian[left_cross_idx[-1]:left_cross_idx[-1]+2], x_fwhm[left_cross_idx[-1]:left_cross_idx[-1]+2])
            plt.plot(x_left_plot, half_max_val, 'go', markersize=8, label='Left FWHM point')
        else:
            x_left_plot = None

        # Find points on right of peak where y crosses half_max
        right_cross_idx = np.where((y_gaussian[peak_idx:] <= half_max_val) & (y_gaussian[peak_idx-1:-1] > half_max_val))[0] + peak_idx
        if right_cross_idx.size > 0:
            x_right_plot = np.interp(half_max_val, y_gaussian[right_cross_idx[0]-1:right_cross_idx[0]+1], x_fwhm[right_cross_idx[0]-1:right_cross_idx[0]+1])
            plt.plot(x_right_plot, half_max_val, 'go', markersize=8, label='Right FWHM point')
        else:
            x_right_plot = None

        if x_left_plot and x_right_plot:
            plt.vlines(x_left_plot, 0, half_max_val, color='grey', linestyle=':', linewidth=0.8)
            plt.vlines(x_right_plot, 0, half_max_val, color='grey', linestyle=':', linewidth=0.8)
            plt.annotate(f'FWHM: {fwhm:.2f}', xy=(x_left_plot + fwhm / 2, half_max_val * 1.1),
                         ha='center', va='bottom', bbox=dict(boxstyle="round,pad=0.3", fc="yellow", ec="k", lw=0.5, alpha=0.6))

    plt.title("FWHM Calculation Example")
    plt.xlabel("X-axis (Wavelength)")
    plt.ylabel("Y-axis (Intensity)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

    print("\n--- math_utils.py tests complete ---")