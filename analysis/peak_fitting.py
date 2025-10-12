"""
Peak Fitting Engine for Deconvolving Spectral Features.

This module provides the core functionality for fitting spectral peaks using various
physical lineshape models. It is built upon `scipy.optimize.curve_fit` and
is designed to be both powerful for complex, overlapping peaks and robust against
common fitting issues.

Key Features:
- Standard peak models: Gaussian, Lorentzian, Voigt, and Pseudo-Voigt.
- A dynamic composite model builder to fit multiple, mixed-type peaks simultaneously.
- Comprehensive output including optimized parameters, uncertainties, the fitted
  curve, residuals, and goodness-of-fit statistics (R², Reduced Chi-Squared).
- Robust error handling for non-convergence and invalid inputs.
"""

from typing import Any, Callable, Dict, List, Literal, Tuple, Union, Optional
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import voigt_profile

# Assuming project structure for imports
from core.errors import SparcnyxInvalidDataError, SparcnyxFitError
from utils.math_utils import calculate_r_squared, calculate_reduced_chi_squared

# Type alias for numeric arrays for enhanced readability
NumericArray = Union[np.ndarray, List[float]]
PeakModelType = Literal["Gaussian", "Lorentzian", "Voigt", "Pseudo-Voigt"]

# --- PEAK MODEL DEFINITIONS ---

def gaussian(x: float, amplitude: float, center: float, sigma: float) -> float:
    """
    Gaussian lineshape function.
    Formula: A * exp(-(x - μ)² / (2 * σ²))
    """
    return amplitude * np.exp(-((x - center)**2) / (2 * sigma**2))

def lorentzian(x: float, amplitude: float, center: float, gamma: float) -> float:
    """
    Lorentzian lineshape function.
    Formula: A * (γ² / ((x - μ)² + γ²))
    """
    return amplitude * (gamma**2 / ((x - center)**2 + gamma**2))

def voigt(x: float, amplitude: float, center: float, sigma: float, gamma: float) -> float:
    """
    Voigt lineshape function, a convolution of Gaussian and Lorentzian.
    Utilizes the efficient implementation from `scipy.special.voigt_profile`.
    Note: `voigt_profile` is scaled, so we multiply by amplitude to match.
    """
    # The voigt_profile is proportional to the real part of the Faddeeva function
    # It needs to be scaled correctly by the amplitude.
    # The prefactor sqrt(2*pi)*sigma is to normalize the Gaussian area before convolution.
    return amplitude * voigt_profile(x - center, sigma, gamma)


def pseudo_voigt(x: float, amplitude: float, center: float, fwhm: float, eta: float) -> float:
    """

    Pseudo-Voigt lineshape, a linear combination of Gaussian and Lorentzian.
    Formula: A * [η * L(x, μ, FWHM) + (1 - η) * G(x, μ, FWHM)]
    where L and G are Lorentzian and Gaussian profiles of the same FWHM.
    """
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2))) # Convert FWHM to sigma for Gaussian
    gamma = fwhm / 2 # Convert FWHM to gamma for Lorentzian
    
    g = np.exp(-((x - center)**2) / (2 * sigma**2))
    l = gamma**2 / ((x - center)**2 + gamma**2)
    return amplitude * (eta * l + (1 - eta) * g)


# --- COMPOSITE MODEL BUILDER ---

# Dictionary mapping model names to functions and their parameter counts
MODEL_REGISTRY = {
    "Gaussian": {"func": gaussian, "n_params": 3},
    "Lorentzian": {"func": lorentzian, "n_params": 3},
    "Voigt": {"func": voigt, "n_params": 4},
    "Pseudo-Voigt": {"func": pseudo_voigt, "n_params": 4},
}

def create_composite_model(model_types: List[PeakModelType]) -> Callable:
    """
    Dynamically creates a composite model function for fitting multiple peaks.

    Args:
        model_types: A list of strings, where each string is a key in MODEL_REGISTRY
                     (e.g., ['Gaussian', 'Lorentzian']).

    Returns:
        A callable function `f(x, *params)` that represents the sum of all
        specified peak models. The `params` are a flattened list of individual
        peak parameters.
    """
    def composite_model(x: NumericArray, *params: float) -> np.ndarray:
        result = np.zeros_like(x, dtype=np.float64)
        param_idx = 0
        for model_name in model_types:
            model_info = MODEL_REGISTRY[model_name]
            n_params = model_info["n_params"]
            model_func = model_info["func"]
            
            # Unpack the parameters for the current peak
            current_params = params[param_idx : param_idx + n_params]
            result += model_func(x, *current_params)
            
            param_idx += n_params
        return result
    
    return composite_model


# --- CORE FITTING FUNCTION ---

def fit_peaks_in_region(
    x_data: NumericArray,
    y_data: NumericArray,
    initial_guesses: List[List[float]],
    model_types: List[PeakModelType],
    parameter_bounds: Tuple[List[float], List[float]],
    y_errors: Optional[NumericArray] = None
) -> Dict[str, Any]:
    """
    Fits one or more peaks in a specified region of a spectrum.

    Args:
        x_data: The 1D array of x-values for the fitting region.
        y_data: The 1D array of y-values for the fitting region.
        initial_guesses: A list of lists, where each inner list contains the
                         initial parameter guesses for one peak.
        model_types: A list of model names (e.g., 'Gaussian') corresponding
                     to each peak in `initial_guesses`.
        parameter_bounds: A tuple of two lists: (lower_bounds, upper_bounds).
                          Bounds are flattened in the same order as initial_guesses.
        y_errors: Optional array of uncertainties for each y_data point. Used
                  for calculating reduced chi-squared and for weighted fitting.

    Returns:
        A dictionary containing the detailed results of the fit:
        - `success`: Boolean indicating if the fit converged.
        - `optimized_params`: List of lists with the final parameters for each peak.
        - `param_uncertainties`: List of lists with the standard deviation for each parameter.
        - `y_fit`: The calculated fitted curve using the optimized parameters.
        - `residuals`: The difference `y_data - y_fit`.
        - `r_squared`: The R-squared value for the fit.
        - `reduced_chi_squared`: The reduced chi-squared statistic (if y_errors provided).
        - `message`: A message from the optimizer.

    Raises:
        SparcnyxInvalidDataError: For mismatched input shapes or invalid parameters.
        SparcnyxFitError: If the fitting process fails catastrophically.
    """
    # --- Input Validation ---
    if len(initial_guesses) != len(model_types):
        raise SparcnyxInvalidDataError("Length of `initial_guesses` must match `model_types`.")
    
    x_arr = np.asarray(x_data)
    y_arr = np.asarray(y_data)

    # Flatten initial guesses and check parameter counts
    flat_guesses = []
    total_params = 0
    for i, model_name in enumerate(model_types):
        n_params = MODEL_REGISTRY[model_name]["n_params"]
        if len(initial_guesses[i]) != n_params:
            raise SparcnyxInvalidDataError(
                f"Peak {i} ({model_name}) requires {n_params} initial guess parameters, "
                f"but received {len(initial_guesses[i])}."
            )
        flat_guesses.extend(initial_guesses[i])
        total_params += n_params

    if len(flat_guesses) != len(parameter_bounds[0]) or len(flat_guesses) != len(parameter_bounds[1]):
        raise SparcnyxInvalidDataError("Length of parameter bounds must match the total number of parameters.")
    
    # --- Fitting ---
    composite_model = create_composite_model(model_types)
    
    try:
        # sigma for curve_fit is the uncertainty in y_data (1/weight)
        # It's used for both weighting the fit and calculating the covariance matrix.
        popt, pcov = curve_fit(
            f=composite_model,
            xdata=x_arr,
            ydata=y_arr,
            p0=flat_guesses,
            bounds=parameter_bounds,
            sigma=y_errors,
            absolute_sigma=True if y_errors is not None else False, # Treat sigma as true std dev if provided
            method='lm' # Levenberg-Marquardt is robust for these problems
        )
        success = True
        message = "Fit converged successfully."
        
    except RuntimeError as e:
        # This is the typical exception for non-convergence
        raise SparcnyxFitError(model_name=str(model_types), message=f"Fit failed to converge: {e}")
    except ValueError as e:
        # Can be raised for invalid bounds or other input issues
        raise SparcnyxInvalidDataError(message=f"Invalid input provided to curve_fit: {e}")

    # --- Unpack and Structure Results ---
    y_fit = composite_model(x_arr, *popt)
    residuals = y_arr - y_fit
    
    # Extract uncertainties (sqrt of diagonal of covariance matrix)
    param_uncertainties = np.sqrt(np.diag(pcov))
    
    # De-flatten the optimized parameters and their uncertainties
    optimized_params_list = []
    param_uncertainties_list = []
    param_idx = 0
    for model_name in model_types:
        n_params = MODEL_REGISTRY[model_name]["n_params"]
        optimized_params_list.append(popt[param_idx : param_idx + n_params].tolist())
        param_uncertainties_list.append(param_uncertainties[param_idx : param_idx + n_params].tolist())
        param_idx += n_params

    # --- Calculate Goodness-of-Fit ---
    r_squared = calculate_r_squared(y_arr, y_fit)
    
    reduced_chi_sq = None
    if y_errors is not None:
        y_err_arr = np.asarray(y_errors)
        # Ensure errors are not zero to avoid division errors
        y_err_arr[y_err_arr < np.finfo(float).eps] = 1.0
        reduced_chi_sq = calculate_reduced_chi_squared(
            y_true=y_arr,
            y_pred=y_fit,
            errors=y_err_arr,
            num_params=total_params
        )

    return {
        "success": success,
        "optimized_params": optimized_params_list,
        "param_uncertainties": param_uncertainties_list,
        "y_fit": y_fit,
        "residuals": residuals,
        "r_squared": r_squared,
        "reduced_chi_squared": reduced_chi_sq,
        "message": message
    }