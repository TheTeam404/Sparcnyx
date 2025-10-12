"""
Automated Peak Fitting and Model Selection Engine.

This module implements the logic for the "Automated Peak Fitting with Reduced
Chi-Squared Ranking" feature. It intelligently searches through various
combinations of peak numbers and model types to find the optimal fit for a
selected spectral region.

The core class, `AutoPeakFitter`, orchestrates this search, using statistical
metrics to rank the quality of each potential fit. The primary ranking metric is
the Reduced Chi-Squared (χ²ν) statistic, which assesses the goodness-of-fit
while accounting for the number of free parameters. Akaike Information Criterion
(AIC) and Bayesian Information Criterion (BIC) are also calculated as they are
powerful tools for model selection, penalizing complexity.
"""

import itertools
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np

# Assuming project structure for imports
from core.errors import SparcnyxInvalidDataError, SparcnyxFitError
from analysis.peak_detection import find_spectral_peaks
from analysis.peak_fitting import (
    fit_peaks_in_region,
    MODEL_REGISTRY,
    PeakModelType,
)
from utils.math_utils import estimate_noise_floor, calculate_aic, calculate_bic


UncertaintyMethod = Literal[
    "Constant Absolute", "Constant Relative", "Estimate from Noise Floor", "Poisson"
]

class AutoPeakFitter:
    """
    Finds and ranks the best peak fitting models for a spectral region.
    """

    def __init__(self,
                 x_data: np.ndarray,
                 y_data: np.ndarray,
                 progress_callback: Optional[Callable[[int, int, str], None]] = None):
        """
        Initializes the AutoPeakFitter.

        Args:
            x_data: The 1D array of x-values for the fitting region.
            y_data: The 1D array of y-values for the fitting region.
            progress_callback: An optional function to report progress.
                               Receives (current_step, total_steps, message).
        """
        self.x = np.asarray(x_data)
        self.y = np.asarray(y_data)
        self.progress_callback = progress_callback
        self.results: List[Dict[str, Any]] = []

    def _estimate_uncertainty(self, method: UncertaintyMethod, value: float = 0.0) -> np.ndarray:
        """
        Estimates the uncertainty (sigma) for each y-data point.

        Args:
            method: The method to use for uncertainty estimation.
            value: An associated value (e.g., the constant error or relative percentage).

        Returns:
            A NumPy array of the same size as y_data with the estimated uncertainties.
        """
        if method == "Constant Absolute":
            if value <= 0:
                raise SparcnyxInvalidDataError("Absolute error value must be positive.")
            return np.full_like(self.y, value)
        elif method == "Constant Relative":
            if not (0 < value < 100):
                raise SparcnyxInvalidDataError("Relative error percentage must be between 0 and 100.")
            return self.y * (value / 100.0)
        elif method == "Estimate from Noise Floor":
            noise_floor = estimate_noise_floor(self.y)
            return np.full_like(self.y, noise_floor)
        elif method == "Poisson":
            # Assuming signal is in counts. sigma = sqrt(signal).
            # Add a small value to prevent sqrt(0).
            return np.sqrt(np.maximum(self.y, 1e-9))
        else:
            raise SparcnyxInvalidDataError(f"Unknown uncertainty estimation method: {method}")

    def _generate_initial_guesses(self, num_peaks: int) -> Tuple[List[Dict], List[List[float]]]:
        """
        Generates initial parameter guesses by performing a preliminary peak find.
        """
        # Find prominent peaks to seed the fit
        prominence_guess = (self.y.max() - np.median(self.y)) * 0.05
        prelim_peaks = find_spectral_peaks(self.x, self.y, prominence=prominence_guess)

        if not prelim_peaks:
            return [], [] # Cannot proceed without initial peaks

        # Sort peaks by height and take the top `num_peaks`
        prelim_peaks.sort(key=lambda p: p['height'], reverse=True)
        top_peaks = prelim_peaks[:num_peaks]
        
        # Default guesses for different models. Each list corresponds to one peak.
        guesses = []
        for peak in top_peaks:
            center = peak['x_position']
            amplitude = peak['height']
            # Estimate FWHM from width property (in data points)
            fwhm_guess = (self.x[min(len(self.x) - 1, int(peak['index'] + peak['width']))] - 
                          self.x[max(0, int(peak['index'] - peak['width']))])
            
            # Guesses in the order: [amplitude, center, param3, param4]
            # This order is consistent across all models
            guesses.append([
                amplitude,
                center,
                fwhm_guess / 2.355, # sigma guess
                fwhm_guess / 2.0,    # gamma guess
                fwhm_guess,          # fwhm guess
                0.5                  # eta guess
            ])
            
        return top_peaks, guesses


    def run(self,
            min_peaks: int,
            max_peaks: int,
            model_types: List[PeakModelType],
            uncertainty_method: UncertaintyMethod,
            uncertainty_value: float = 0.0):
        """
        Executes the automated fitting and ranking process.

        Args:
            min_peaks: The minimum number of peaks to test in a fit.
            max_peaks: The maximum number of peaks to test in a fit.
            model_types: A list of peak models to consider (e.g., ['Gaussian', 'Lorentzian']).
            uncertainty_method: The method for estimating y-uncertainties.
            uncertainty_value: The value associated with the uncertainty method.
        """
        self.results = []
        y_errors = self._estimate_uncertainty(uncertainty_method, uncertainty_value)
        
        # Generate all model combinations to test
        search_combinations = []
        for k in range(min_peaks, max_peaks + 1):
            # For `k` peaks, find all combinations of model types with replacement
            for model_combo in itertools.product(model_types, repeat=k):
                search_combinations.append(list(model_combo))
        
        total_fits = len(search_combinations)
        
        for i, model_combo in enumerate(search_combinations):
            num_peaks = len(model_combo)
            if self.progress_callback:
                msg = f"Testing {num_peaks}-peak model: {', '.join(model_combo)}"
                self.progress_callback(i + 1, total_fits, msg)

            prelim_peaks, initial_guesses_full = self._generate_initial_guesses(num_peaks)
            
            if len(prelim_peaks) < num_peaks:
                continue # Not enough initial peaks found for this combination

            # --- Prepare parameters for this specific model combination ---
            guesses = []
            bounds_lower = []
            bounds_upper = []
            x_range = self.x.max() - self.x.min()

            for j in range(num_peaks):
                amp, cen, sig, gam, fwhm, eta = initial_guesses_full[j]
                
                # Bounds: [amp, cen, p3, p4]
                b_lower = [amp * 0.1, cen - x_range * 0.1, 0, 0]
                b_upper = [amp * 2.0, cen + x_range * 0.1, x_range, x_range]

                model_name = model_combo[j]
                if model_name == 'Gaussian':
                    guesses.append([amp, cen, sig])
                    bounds_lower.extend(b_lower[:3])
                    bounds_upper.extend(b_upper[:3])
                elif model_name == 'Lorentzian':
                    guesses.append([amp, cen, gam])
                    bounds_lower.extend(b_lower[:3])
                    bounds_upper.extend(b_upper[:3])
                elif model_name == 'Voigt':
                    guesses.append([amp, cen, sig, gam])
                    bounds_lower.extend(b_lower[:4])
                    bounds_upper.extend(b_upper[:4])
                elif model_name == 'Pseudo-Voigt':
                    guesses.append([amp, cen, fwhm, eta])
                    bounds_lower.extend([b_lower[0], b_lower[1], 0, 0]) # FWHM > 0, eta in [0,1]
                    bounds_upper.extend([b_upper[0], b_upper[1], x_range, 1])
            
            # --- Attempt the fit ---
            try:
                fit_result = fit_peaks_in_region(
                    x_data=self.x,
                    y_data=self.y,
                    initial_guesses=guesses,
                    model_types=model_combo,
                    parameter_bounds=(bounds_lower, bounds_upper),
                    y_errors=y_errors
                )

                if fit_result["success"]:
                    # --- Calculate Ranking Metrics ---
                    n_data = len(self.y)
                    n_params = len(bounds_lower)
                    ss_residual = np.sum(fit_result["residuals"]**2)
                    
                    fit_result['aic'] = calculate_aic(n_data, n_params, ss_residual)
                    fit_result['bic'] = calculate_bic(n_data, n_params, ss_residual)
                    
                    # Add model info to the result for display
                    fit_result['model_combo'] = model_combo
                    fit_result['num_peaks'] = num_peaks
                    
                    # Score is inverse distance of chi-squared from 1.0 (higher is better)
                    chi_sq = fit_result.get('reduced_chi_squared')
                    if chi_sq is not None and chi_sq > 0:
                        fit_result['score'] = 1.0 / (abs(chi_sq - 1.0) + 1e-9)
                    else:
                        fit_result['score'] = -np.inf # Invalid chi-squared
                    
                    self.results.append(fit_result)
            
            except (SparcnyxFitError, SparcnyxInvalidDataError):
                # This combination failed to converge or had bad inputs, skip it
                continue
    
    def get_ranked_results(self) -> List[Dict[str, Any]]:
        """
        Returns the collected fit results, sorted by the primary scoring metric.
        
        The primary ranking is by Reduced Chi-Squared, where values closest to 1.0
        are considered best.
        """
        # Sort by score in descending order (higher score is better)
        self.results.sort(key=lambda r: r.get('score', -np.inf), reverse=True)
        return self.results