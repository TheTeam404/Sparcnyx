"""
Automated Preprocessing Optimization Engine.

This module provides the core logic for the "Automated Best Preprocessing"
feature. It systematically tests various combinations of baseline correction,
smoothing, and normalization techniques to find the optimal pipeline for a
given spectrum.

The optimization is guided by a quantitative scoring function that evaluates the
quality of a processed spectrum based on a weighted combination of four key metrics:
1.  **Signal-to-Noise Ratio (SNR):** Higher is better.
2.  **Baseline Flatness:** Flatter (closer to zero variance) is better.
3.  **Peak Sharpness:** Sharper peaks (smaller FWHM) are better.
4.  **Smoothness (Denoising):** Less high-frequency noise is better.

The engine uses a pragmatic, staged search strategy to explore a predefined
parameter space, ensuring a balance between thoroughness and performance.
"""

import copy
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Tuple
from scipy.signal import find_peaks

# Assuming project structure for imports
from core.spectrum_data import SpectrumData
from core.errors import SparcnyxProcessingError
from utils.math_utils import estimate_noise_floor, calculate_fwhm
from processing.preprocessing_pipeline import PreprocessingPipeline, PreprocessingStep
from processing import baseline_correction as bc
from processing import smoothing as sm
from processing import normalization as norm


class AutoPreprocessor:
    """
    Finds the optimal preprocessing pipeline for a given spectrum.
    """

    # --- CONFIGURABLE SEARCH SPACE ---
    # This dictionary defines the methods and parameters to be tested.
    # It can be easily extended to include new techniques or parameter ranges.
    SEARCH_SPACE = {
        'baseline': [
            {'func': bc.als_baseline, 'name': 'ALS Baseline', 'params': {'lam': 1e5, 'p': 0.01}},
            {'func': bc.als_baseline, 'name': 'ALS Baseline (Aggressive)', 'params': {'lam': 1e7, 'p': 0.001}},
            # Note: Polynomial and Wavelet are omitted by default as they require more
            # user input (ROI, wavelet type) but could be added for specific use cases.
        ],
        'smoothing': [
            {'func': sm.savitzky_golay_smooth, 'name': 'Savitzky-Golay', 'params': {'window_length': 11, 'polyorder': 3}},
            {'func': sm.gaussian_smooth, 'name': 'Gaussian Smooth', 'params': {'sigma': 2.0}},
            {'func': sm.median_smooth, 'name': 'Median Filter', 'params': {'window_length': 5}},
        ],
        'normalization': [
            {'func': norm.min_max_scale, 'name': 'Min-Max Scale', 'params': {}},
            {'func': norm.vector_normalize, 'name': 'Vector Normalize', 'params': {}},
        ]
    }

    def __init__(self,
                 spectrum: SpectrumData,
                 weights: Dict[str, float],
                 progress_callback: Optional[Callable[[int, int, str], None]] = None):
        """
        Initializes the AutoPreprocessor.

        Args:
            spectrum: The raw SpectrumData object to optimize for.
            weights: A dictionary with weights for the scoring function.
                     Keys must be: 'w_snr', 'w_flatness', 'w_sharpness', 'w_denoise'.
            progress_callback: An optional function to report progress.
                               Receives (current_step, total_steps, message).
        """
        self.spectrum = spectrum
        self.weights = weights
        self.progress_callback = progress_callback

        self.best_pipeline: Optional[PreprocessingPipeline] = None
        self.best_score: float = -np.inf
        self.best_metrics: Dict[str, float] = {}

    def _calculate_metrics(self, processed_spectrum: SpectrumData) -> Dict[str, float]:
        """Calculates all quality metrics for a processed spectrum."""
        y = processed_spectrum.intensity
        x = processed_spectrum.wavelength

        # 1. SNR Metric
        noise_floor = estimate_noise_floor(y, percentile=10)
        signal_max = y.max()
        snr = (signal_max - noise_floor) / (noise_floor + 1e-9) # add epsilon for stability

        # 2. Baseline Flatness Metric (inverse of variance of baseline regions)
        # Simple heuristic: assume lowest 20% of signal is baseline
        baseline_mask = y < np.percentile(y, 20)
        flatness = 1.0 / (np.std(y[baseline_mask]) + 1e-9)
        
        # 3. Peak Sharpness Metric (inverse of mean FWHM of prominent peaks)
        prominence = (y.max() - np.median(y)) * 0.1 # Find peaks with at least 10% prominence
        peaks, _ = find_peaks(y, prominence=prominence, width=5)
        if len(peaks) > 0:
            fwhms = [calculate_fwhm(x, y, x[p]) for p in peaks]
            valid_fwhms = [f for f in fwhms if f is not None and f > 0]
            sharpness = 1.0 / (np.mean(valid_fwhms) + 1e-9) if valid_fwhms else 0
        else:
            sharpness = 0 # No peaks found, no sharpness score

        # 4. Smoothness/Denoise Metric (inverse of high-frequency noise)
        # Use the Total Variation Denoising concept: sum of absolute differences
        denoise_metric = 1.0 / (np.sum(np.abs(np.diff(y))) + 1e-9)

        return {
            'snr': snr,
            'flatness': flatness,
            'sharpness': sharpness,
            'denoise': denoise_metric
        }

    def _normalize_and_score(self, metrics: Dict[str, float],
                             base_metrics: Dict[str, float]) -> float:
        """
        Normalizes metrics against the baseline and computes the weighted score.

        Metrics are normalized to prevent any single metric from dominating due
        to scale differences. Normalized score = metric / base_metric.
        """
        norm_snr = metrics['snr'] / (base_metrics['snr'] + 1e-9)
        norm_flatness = metrics['flatness'] / (base_metrics['flatness'] + 1e-9)
        norm_sharpness = metrics['sharpness'] / (base_metrics['sharpness'] + 1e-9)
        norm_denoise = metrics['denoise'] / (base_metrics['denoise'] + 1e-9)
        
        score = (self.weights.get('w_snr', 0) * norm_snr +
                 self.weights.get('w_flatness', 0) * norm_flatness +
                 self.weights.get('w_sharpness', 0) * norm_sharpness +
                 self.weights.get('w_denoise', 0) * norm_denoise)
        
        return score

    def find_best_pipeline(self) -> Tuple[PreprocessingPipeline, float, Dict[str, float]]:
        """
        Executes the search for the best preprocessing pipeline.

        Returns:
            A tuple containing:
            - The best PreprocessingPipeline found.
            - The final score of the best pipeline.
            - A dictionary of the raw metrics for the best pipeline.
        """
        # Calculate metrics on the original, raw spectrum to use as a baseline for normalization
        base_metrics = self._calculate_metrics(self.spectrum)
        
        # Staged search:
        # Stage 1: Find best baseline correction
        # Stage 2: With best baseline, find best smoother
        # Stage 3: With best baseline+smoother, find best normalizer

        # We will build up the best pipeline step-by-step
        best_pipeline_so_far = PreprocessingPipeline(self.spectrum)
        
        # Total combinations for progress reporting
        total_steps = len(self.SEARCH_SPACE['baseline']) + \
                      len(self.SEARCH_SPACE['smoothing']) + \
                      len(self.SEARCH_SPACE['normalization'])
        current_step_count = 0

        # --- Stage 1: Find Best Baseline ---
        stage_best_score = -np.inf
        best_baseline_step = None

        for bc_params in self.SEARCH_SPACE['baseline']:
            current_step_count += 1
            if self.progress_callback:
                self.progress_callback(current_step_count, total_steps, f"Testing: {bc_params['name']}")

            pipeline = copy.deepcopy(best_pipeline_so_far)
            step = PreprocessingStep(func=bc_params['func'], params=bc_params['params'], name=bc_params['name'])
            pipeline.add_step(step)
            
            try:
                processed_spectrum = pipeline.apply()
                metrics = self._calculate_metrics(processed_spectrum)
                score = self._normalize_and_score(metrics, base_metrics)

                if score > stage_best_score:
                    stage_best_score = score
                    best_baseline_step = step
            except SparcnyxProcessingError:
                # This combination failed, skip it
                continue
        
        if best_baseline_step:
            best_pipeline_so_far.add_step(best_baseline_step)
            self.best_score = stage_best_score

        # --- Stage 2: Find Best Smoother ---
        stage_best_score = self.best_score
        best_smoother_step = None

        for sm_params in self.SEARCH_SPACE['smoothing']:
            current_step_count += 1
            if self.progress_callback:
                self.progress_callback(current_step_count, total_steps, f"Testing: {sm_params['name']}")

            pipeline = copy.deepcopy(best_pipeline_so_far)
            step = PreprocessingStep(func=sm_params['func'], params=sm_params['params'], name=sm_params['name'])
            pipeline.add_step(step)
            
            try:
                processed_spectrum = pipeline.apply()
                metrics = self._calculate_metrics(processed_spectrum)
                score = self._normalize_and_score(metrics, base_metrics)

                if score > stage_best_score:
                    stage_best_score = score
                    best_smoother_step = step
            except SparcnyxProcessingError:
                continue

        if best_smoother_step:
            best_pipeline_so_far.add_step(best_smoother_step)
            self.best_score = stage_best_score
            
        # --- Stage 3: Find Best Normalizer ---
        stage_best_score = self.best_score
        best_norm_step = None
        
        for norm_params in self.SEARCH_SPACE['normalization']:
            current_step_count += 1
            if self.progress_callback:
                self.progress_callback(current_step_count, total_steps, f"Testing: {norm_params['name']}")

            pipeline = copy.deepcopy(best_pipeline_so_far)
            step = PreprocessingStep(func=norm_params['func'], params=norm_params['params'], name=norm_params['name'])
            pipeline.add_step(step)

            try:
                processed_spectrum = pipeline.apply()
                metrics = self._calculate_metrics(processed_spectrum)
                score = self._normalize_and_score(metrics, base_metrics)
                
                if score > stage_best_score:
                    stage_best_score = score
                    best_norm_step = step
            except SparcnyxProcessingError:
                continue

        if best_norm_step:
            best_pipeline_so_far.add_step(best_norm_step)
            self.best_score = stage_best_score
        
        # Final calculation of metrics for the best pipeline
        final_processed_spectrum = best_pipeline_so_far.apply()
        self.best_metrics = self._calculate_metrics(final_processed_spectrum)
        self.best_pipeline = best_pipeline_so_far
        
        return self.best_pipeline, self.best_score, self.best_metrics
