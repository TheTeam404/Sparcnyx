"""Checks the processing and analysis functions on synthetic data with known answers."""

import numpy as np
import pytest

from analysis.auto_peak_fitting import AutoPeakFitter
from analysis.chemometrics import ann_analysis, lda_analysis, pca_analysis, plsda_analysis, svm_analysis
from analysis.element_id import match_peaks_to_database
from analysis.peak_detection import find_spectral_peaks
from analysis.peak_fitting import fit_peaks_in_region
from core.spectrum_data import SpectrumData
from processing import baseline_correction, normalization, smoothing
from processing.preprocessing_pipeline import PreprocessingPipeline, PreprocessingStep

# Well-known lines (nm) with made-up heights.
LINES = [(279.553, "Mg", "II", 1000), (285.213, "Mg", "I", 600), (393.366, "Ca", "II", 900),
         (394.401, "Al", "I", 300), (396.152, "Al", "I", 550), (396.847, "Ca", "II", 500),
         (422.673, "Ca", "I", 700)]
DATABASE = [{"wavelength": w, "element": e, "ionization_state": s} for w, e, s, _ in LINES]


def gaussian(x, center, height, sigma=0.08):
    return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)


@pytest.fixture
def spectrum():
    x = np.linspace(275.0, 430.0, 2584)
    t = (x - x[0]) / (x[-1] - x[0])
    baseline = 200 + 150 * np.sin(np.pi * t) + 80 * t
    noise = np.random.default_rng(404).normal(0, 3, x.size)
    return x, baseline + sum(gaussian(x, w, h) for w, _, _, h in LINES) + noise, baseline


def test_baseline_peaks_and_elements(spectrum):
    x, y, true_baseline = spectrum
    baseline = baseline_correction.als_baseline(y, lam=1e5, p=0.01)
    assert np.max(np.abs(baseline - true_baseline)) < 20
    peaks = find_spectral_peaks(x, y - baseline, prominence=100)
    assert [p["x_position"] for p in peaks] == pytest.approx([line[0] for line in LINES], abs=0.06)
    matches = match_peaks_to_database([{"center": p["x_position"], "amplitude": p["height"]} for p in peaks],
                                      DATABASE, tolerance=0.1)
    assert [m[0]["element"] for m in matches.values()] == [line[1] for line in LINES]


def test_pipeline_with_undo_and_redo(spectrum):
    x, y, _ = spectrum
    original = SpectrumData(x, y, label="synthetic")
    pipeline = PreprocessingPipeline(original)
    pipeline.add_step(PreprocessingStep(smoothing.gaussian_smooth, {"sigma": 1.0}, "Smooth"))
    pipeline.add_step(PreprocessingStep(normalization.min_max_scale, {}, "Scale"))
    assert pipeline.apply().intensity.max() == pytest.approx(1.0)
    pipeline.undo()
    assert len(pipeline.steps) == 1 and pipeline.apply().intensity.max() > 100
    pipeline.redo()
    assert len(pipeline.steps) == 2
    assert np.array_equal(original.intensity, y)


@pytest.mark.parametrize("function,args", [
    (smoothing.savitzky_golay_smooth, (11, 3)), (smoothing.moving_average_smooth, (5,)),
    (smoothing.median_smooth, (5,)), (smoothing.gaussian_smooth, (1.5,)), (smoothing.wavelet_denoise, ())])
def test_smoothing_lowers_noise(function, args):
    clean = np.sin(np.linspace(0, 10, 1024))
    noisy = clean + np.random.default_rng(0).normal(0, 0.2, clean.size)
    assert np.std(function(noisy, *args)[20:-20] - clean[20:-20]) < 0.15


def test_fits_two_overlapping_peaks():
    x = np.linspace(395.5, 397.5, 200)
    y = gaussian(x, 396.152, 550) + gaussian(x, 396.847, 500)
    result = fit_peaks_in_region(x, y, [[500, 396.1, 0.1], [500, 396.9, 0.1]], ["Gaussian", "Gaussian"],
                                 ([0, 395.5, 0.01] * 2, [2000, 397.5, 1.0] * 2))
    assert result["success"] and result["r_squared"] > 0.999
    assert [p[1] for p in result["optimized_params"]] == pytest.approx([396.152, 396.847], abs=0.002)


def test_chemometrics_separate_two_materials():
    rng = np.random.default_rng(5)
    x = np.linspace(391.0, 398.0, 141)
    labels = np.array(["a", "b"] * 15)
    data = np.array([gaussian(x, 393.366, 500 if k == "a" else 200) + gaussian(x, 396.152, 100 if k == "a" else 400)
                     + rng.normal(0, 3, x.size) for k in labels])
    pca = pca_analysis.perform_pca(data, 2, scaling="Mean Center")
    assert pca["explained_variance_ratio"][0] > 0.9
    a, b = pca["scores"][labels == "a", 0], pca["scores"][labels == "b", 0]
    assert a.max() < b.min() or b.max() < a.min()
    for result in (plsda_analysis.perform_plsda(data, labels, 2), lda_analysis.perform_lda(data, labels),
                   svm_analysis.perform_svm(data, labels), ann_analysis.perform_ann(data, labels)):
        assert result["model"] is not None
