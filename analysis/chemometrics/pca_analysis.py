"""
Principal Component Analysis (PCA) for Exploratory Spectral Data Analysis.

This module provides the core functionality for performing PCA on a dataset
of multiple spectra. PCA is a powerful unsupervised learning technique used for
dimensionality reduction and visualizing the dominant patterns and variance within
a dataset.

The main function, `perform_pca`, handles data scaling (a critical prerequisite
for PCA) and wraps the robust `sklearn.decomposition.PCA` implementation,
returning all the necessary components for interpretation and plotting.
"""

from typing import Dict, Any, Literal, Union, List
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Assuming project structure for imports
from core.errors import SparcnyxInvalidDataError, SparcnyxProcessingError

# Type alias for numeric arrays for enhanced readability
NumericArray = Union[np.ndarray, List[List[float]]]
ScalingMethod = Literal["None", "Mean Center", "Auto-scale"]

def perform_pca(
    data: NumericArray,
    n_components: int,
    scaling: ScalingMethod = "Auto-scale"
) -> Dict[str, Any]:
    """
    Performs Principal Component Analysis on a spectral dataset.

    This function takes a 2D array of spectra, applies the specified scaling,
    and then fits a PCA model to reduce its dimensionality.

    Args:
        data: A 2D NumPy array where rows represent individual samples (spectra)
              and columns represent features (wavelengths).
        n_components: The number of principal components to compute.
        scaling: The data scaling method to apply before PCA.
                 - 'None': No scaling is applied.
                 - 'Mean Center': Subtracts the mean from each feature (column).
                 - 'Auto-scale': Mean centers and then scales to unit variance
                   (Z-score). This is generally recommended for PCA.

    Returns:
        A dictionary containing the complete results of the PCA:
        - `scores`: The transformed data in the principal component space
          (shape: n_samples x n_components). Used for the scores plot.
        - `loadings`: The principal axes in the original feature space
          (shape: n_components x n_features). Used for the loadings plot.
        - `explained_variance_ratio`: A 1D array where each element is the
          percentage of variance explained by the corresponding component.
        - `cumulative_explained_variance`: A 1D array of the cumulative sum
          of explained variance.
        - `model`: The fitted `sklearn.decomposition.PCA` object for advanced use.
        - `scaler`: The fitted `sklearn.preprocessing.StandardScaler` object
          used for scaling, allowing inverse transforms.

    Raises:
        SparcnyxInvalidDataError: If the input data is not a 2D array, if
                                  n_components is invalid, or if there are
                                  not enough samples.
        SparcnyxProcessingError: If the PCA fitting process fails.
    """
    # --- Input Validation ---
    data_arr = np.asarray(data, dtype=np.float64)
    if data_arr.ndim != 2:
        raise SparcnyxInvalidDataError(
            message=f"Input data must be a 2D array (samples x features), but got {data_arr.ndim} dimensions."
        )

    n_samples, n_features = data_arr.shape
    if n_samples < 2:
        raise SparcnyxInvalidDataError(
            message=f"PCA requires at least 2 samples, but got {n_samples}."
        )

    max_components = min(n_samples, n_features)
    if not (0 < n_components <= max_components):
        raise SparcnyxInvalidDataError(
            parameter="n_components",
            value=n_components,
            expected_range=f"Must be an integer between 1 and {max_components} for this dataset."
        )
    
    if scaling not in ["None", "Mean Center", "Auto-scale"]:
        raise SparcnyxInvalidDataError(parameter="scaling", value=scaling,
                                       expected_range="Must be 'None', 'Mean Center', or 'Auto-scale'.")

    # --- Data Scaling ---
    scaler = None
    scaled_data = data_arr.copy()

    if scaling != "None":
        # 'Auto-scale' is mean centering + scaling to unit variance
        # 'Mean Center' is just mean centering
        scale_with_std = (scaling == "Auto-scale")
        scaler = StandardScaler(with_mean=True, with_std=scale_with_std)
        scaled_data = scaler.fit_transform(scaled_data)

    # --- PCA Computation ---
    try:
        pca_model = PCA(n_components=n_components)
        scores = pca_model.fit_transform(scaled_data)

    except Exception as e:
        # Catch potential errors from scikit-learn, e.g., singular value decomposition failures
        raise SparcnyxProcessingError(
            step_name="PCA Computation",
            message=f"An unexpected error occurred during PCA fitting: {e}"
        ) from e

    # --- Structure Results ---
    explained_variance_ratio = pca_model.explained_variance_ratio_
    cumulative_explained_variance = np.cumsum(explained_variance_ratio)
    
    # Loadings are the eigenvectors of the covariance matrix, which are the
    # components of the PCA model.
    loadings = pca_model.components_ # Shape: (n_components, n_features)

    return {
        "scores": scores,
        "loadings": loadings,
        "explained_variance_ratio": explained_variance_ratio,
        "cumulative_explained_variance": cumulative_explained_variance,
        "model": pca_model,
        "scaler": scaler
    }