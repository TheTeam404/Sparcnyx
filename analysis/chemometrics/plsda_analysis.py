# sparcnyx/analysis/chemometrics/plsda_analysis.py

"""
Partial Least Squares Discriminant Analysis (PLS-DA) for Classification.

This module provides the core functionality for performing PLS-DA on a spectral
dataset. PLS-DA is a supervised linear classification method that is particularly
well-suited for datasets with more features (wavelengths) than samples, a common
scenario in spectroscopy. It projects the data onto a smaller number of latent
variables (LVs) that maximize the covariance between the spectral data (X) and
the class labels (Y).

This implementation handles all necessary preprocessing steps, such as data
scaling and label binarization, and returns a comprehensive set of results
for model interpretation and visualization.
"""

from typing import Any, Dict, List, Literal, Tuple, Union 

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import LabelBinarizer, StandardScaler

# Assuming project structure for imports
from core.errors import SparcnyxInvalidDataError, SparcnyxProcessingError

# Type alias for numeric arrays for enhanced readability
NumericArray = Union[np.ndarray, List[List[float]]]
LabelArray = Union[np.ndarray, List[Any]]
ScalingMethod = Literal["None", "Mean Center", "Auto-scale"]


def perform_plsda(
    data: NumericArray,
    labels: LabelArray,
    n_components: int,
    scaling: ScalingMethod = "Auto-scale"
) -> Dict[str, Any]:
    """
    Performs Partial Least Squares Discriminant Analysis on a spectral dataset.

    Args:
        data: A 2D NumPy array where rows are samples and columns are features.
        labels: A 1D array of class labels for each sample. Must have the same
                number of elements as rows in `data`.
        n_components: The number of latent variables (components) to compute.
        scaling: The data scaling method to apply before PLS-DA.

    Returns:
        A dictionary containing the complete results of the PLS-DA model:
        - `x_scores`: The scores for the spectral data (X-block).
        - `y_scores`: The scores for the label data (Y-block).
        - `x_loadings`: The loadings for the spectral data (X-block).
        - `y_loadings`: The loadings for the label data (Y-block).
        - `coefficients`: The regression coefficients of the model.
        - `model`: The fitted `sklearn.cross_decomposition.PLSRegression` object.
        - `scaler`: The fitted `sklearn.preprocessing.StandardScaler` object.
        - `label_binarizer`: The fitted `sklearn.preprocessing.LabelBinarizer` object,
          which stores the class-to-binary mapping.

    Raises:
        SparcnyxInvalidDataError: For invalid inputs or mismatched shapes.
        SparcnyxProcessingError: If the PLS-DA fitting process fails.
    """
    # --- Input Validation ---
    data_arr = np.asarray(data, dtype=np.float64)
    labels_arr = np.asarray(labels)

    if data_arr.ndim != 2:
        raise SparcnyxInvalidDataError(
            message=f"Input data must be 2D, but got {data_arr.ndim} dimensions."
        )
    if labels_arr.ndim != 1:
        raise SparcnyxInvalidDataError(
            message=f"Labels must be a 1D array, but got {labels_arr.ndim} dimensions."
        )

    n_samples, n_features = data_arr.shape
    if n_samples != len(labels_arr):
        raise SparcnyxInvalidDataError(
            message=f"Shape mismatch: data has {n_samples} samples, but labels have {len(labels_arr)}."
        )

    unique_labels = np.unique(labels_arr)
    if len(unique_labels) < 2:
        raise SparcnyxInvalidDataError(
            message=f"PLS-DA requires at least 2 distinct classes, but found {len(unique_labels)}."
        )

    max_components = min(n_samples, n_features)
    if not (0 < n_components <= max_components):
        raise SparcnyxInvalidDataError(
            parameter="n_components", value=n_components,
            expected_range=f"Must be an integer between 1 and {max_components}."
        )

    if scaling not in ["None", "Mean Center", "Auto-scale"]:
        raise SparcnyxInvalidDataError(parameter="scaling", value=scaling,
                                       expected_range="Must be 'None', 'Mean Center', or 'Auto-scale'.")

    # --- Data Preprocessing ---
    # 1. Binarize categorical labels for regression
    label_binarizer = LabelBinarizer()
    y_binary = label_binarizer.fit_transform(labels_arr)
    # If there are only 2 classes, LabelBinarizer returns a 1D array.
    # PLSRegression expects a 2D array, so we reshape.
    if len(unique_labels) == 2:
        y_binary = y_binary.reshape(-1, 1)
        y_binary = np.hstack((1 - y_binary, y_binary))

    # 2. Scale the spectral data
    scaler = None
    scaled_data = data_arr.copy()
    if scaling != "None":
        scale_with_std = (scaling == "Auto-scale")
        scaler = StandardScaler(with_mean=True, with_std=scale_with_std)
        scaled_data = scaler.fit_transform(scaled_data)

    # --- PLS-DA Computation ---
    try:
        pls_model = PLSRegression(n_components=n_components)
        # Fit the model. The `.transform` method is called implicitly.
        pls_model.fit(scaled_data, y_binary)

    except Exception as e:
        raise SparcnyxProcessingError(
            step_name="PLS-DA Computation",
            message=f"An unexpected error occurred during PLS-DA fitting: {e}"
        ) from e

    # --- Structure Results ---
    # Retrieve scores, loadings, and coefficients from the fitted model
    x_scores, y_scores = pls_model.transform(scaled_data, y_binary)

    return {
        "x_scores": x_scores,
        "y_scores": y_scores,
        "x_loadings": pls_model.x_loadings_,
        "y_loadings": pls_model.y_loadings_,
        "coefficients": pls_model.coef_,
        "model": pls_model,
        "scaler": scaler,
        "label_binarizer": label_binarizer
    }


def predict_plsda(
    plsda_results: Dict[str, Any],
    new_data: NumericArray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predicts class labels for new data using a trained PLS-DA model.

    Args:
        plsda_results: The results dictionary returned by `perform_plsda`.
        new_data: A 2D array of new samples to predict (n_new_samples x n_features).

    Returns:
        A tuple containing:
        - `predicted_labels`: The predicted class labels for each new sample.
        - `predicted_probabilities`: The raw predicted regression values (one column per class).

    Raises:
        SparcnyxInvalidDataError: If the new data has an incorrect shape or
                                  if the results dictionary is invalid.
    """
    # --- Input Validation ---
    required_keys = ["model", "scaler", "label_binarizer"]
    if not all(key in plsda_results for key in required_keys):
        raise SparcnyxInvalidDataError(
            message="The `plsda_results` dictionary is missing required model components."
        )
    
    new_data_arr = np.asarray(new_data, dtype=np.float64)
    if new_data_arr.ndim == 1: # Reshape a single sample to be 2D
        new_data_arr = new_data_arr.reshape(1, -1)

    model = plsda_results["model"]
    if new_data_arr.shape[1] != model.x_loadings_.shape[0]:
        raise SparcnyxInvalidDataError(
            message=f"Shape mismatch: model was trained on {model.x_loadings_.shape[0]} features, "
                    f"but new data has {new_data_arr.shape[1]}."
        )

    # --- Preprocess and Predict ---
    # Apply the *same* scaling as was used for training
    scaled_new_data = new_data_arr
    if plsda_results["scaler"]:
        scaled_new_data = plsda_results["scaler"].transform(scaled_new_data)
        
    # Predict the binarized Y-values
    predicted_y = model.predict(scaled_new_data)
    
    # Convert the predicted binary values back to original class labels
    predicted_labels = plsda_results["label_binarizer"].inverse_transform(predicted_y)
    
    return predicted_labels, predicted_y