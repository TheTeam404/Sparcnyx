# sparcnyx/analysis/chemometrics/svm_analysis.py

"""
Support Vector Machine (SVM) for Supervised Classification.

This module provides the core functionality for training and using a Support
Vector Classifier (SVC) on spectral data. SVMs are powerful supervised learning
models capable of performing both linear and non-linear classification by
mapping data to high-dimensional feature spaces.

This implementation wraps the robust `sklearn.svm.SVC` class, handling necessary
data scaling and providing a comprehensive results dictionary for model
evaluation and future predictions. It exposes key hyperparameters like the
kernel type, regularization parameter (C), and kernel coefficients (gamma, degree).
"""

from typing import Any, Dict, List, Literal, Union, Tuple

import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# Assuming project structure for imports
from core.errors import SparcnyxInvalidDataError, SparcnyxProcessingError

# Type alias for numeric arrays for enhanced readability
NumericArray = Union[np.ndarray, List[List[float]]]
LabelArray = Union[np.ndarray, List[Any]]
ScalingMethod = Literal["None", "Mean Center", "Auto-scale"]
KernelType = Literal["linear", "poly", "rbf", "sigmoid"]
GammaType = Union[Literal["scale", "auto"], float]


def perform_svm(
    data: NumericArray,
    labels: LabelArray,
    scaling: ScalingMethod = "Auto-scale",
    kernel: KernelType = "rbf",
    C: float = 1.0,
    gamma: GammaType = "scale",
    degree: int = 3,
) -> Dict[str, Any]:
    """
    Trains a Support Vector Machine classifier on a spectral dataset.

    Args:
        data: A 2D NumPy array where rows are samples and columns are features.
        labels: A 1D array of class labels for each sample.
        scaling: The data scaling method to apply before training.
        kernel: The kernel function to use ('linear', 'poly', 'rbf', 'sigmoid').
        C: The regularization parameter. The strength of the regularization is
           inversely proportional to C. Must be strictly positive.
        gamma: The kernel coefficient for 'rbf', 'poly', and 'sigmoid'.
               - 'scale': 1 / (n_features * X.var())
               - 'auto': 1 / n_features
               - float: A specific value.
        degree: The degree of the polynomial kernel function ('poly'). Ignored by
                other kernels.

    Returns:
        A dictionary containing the results and the trained model:
        - `model`: The fitted `sklearn.svm.SVC` object.
        - `scaler`: The fitted `sklearn.preprocessing.StandardScaler` object.
        - `classes`: The unique class labels known by the model.
        - `support_vectors`: The support vectors identified by the model.
        - `n_support`: The number of support vectors for each class.

    Raises:
        SparcnyxInvalidDataError: For invalid inputs or mismatched shapes.
        SparcnyxProcessingError: If the SVM training process fails.
    """
    # --- Input Validation ---
    data_arr = np.asarray(data, dtype=np.float64)
    labels_arr = np.asarray(labels)

    if data_arr.ndim != 2:
        raise SparcnyxInvalidDataError(
            message=f"Input data must be 2D, but got {data_arr.ndim} dimensions."
        )

    n_samples, _ = data_arr.shape
    if n_samples != len(labels_arr):
        raise SparcnyxInvalidDataError(
            message=f"Shape mismatch: data has {n_samples} samples, but labels have {len(labels_arr)}."
        )

    if len(np.unique(labels_arr)) < 2:
        raise SparcnyxInvalidDataError(
            message=f"SVM requires at least 2 distinct classes, but found {len(np.unique(labels_arr))}."
        )

    if C <= 0:
        raise SparcnyxInvalidDataError(parameter="C", value=C, expected_range="Must be a positive float.")

    # --- Data Preprocessing ---
    scaler = None
    scaled_data = data_arr.copy()
    if scaling != "None":
        scale_with_std = (scaling == "Auto-scale")
        scaler = StandardScaler(with_mean=True, with_std=scale_with_std)
        scaled_data = scaler.fit_transform(scaled_data)

    # --- SVM Training ---
    try:
        # Enable probability estimates for predict_proba functionality
        svm_model = SVC(
            C=C,
            kernel=kernel,
            gamma=gamma,
            degree=degree,
            probability=True
        )
        svm_model.fit(scaled_data, labels_arr)

    except Exception as e:
        raise SparcnyxProcessingError(
            step_name="SVM Training",
            message=f"An unexpected error occurred during SVM training: {e}"
        ) from e

    # --- Structure Results ---
    return {
        "model": svm_model,
        "scaler": scaler,
        "classes": svm_model.classes_,
        "support_vectors": svm_model.support_vectors_,
        "n_support": svm_model.n_support_
    }


def predict_svm(
    svm_results: Dict[str, Any],
    new_data: NumericArray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predicts class labels for new data using a trained SVM model.

    Args:
        svm_results: The results dictionary returned by `perform_svm`.
        new_data: A 2D array of new samples to predict (n_new_samples x n_features).

    Returns:
        A tuple containing:
        - `predicted_labels`: The predicted class labels for each new sample.
        - `predicted_probabilities`: The class probabilities for each new sample.
    """
    # --- Input Validation ---
    if "model" not in svm_results:
        raise SparcnyxInvalidDataError(
            message="The `svm_results` dictionary is missing the 'model' component."
        )

    new_data_arr = np.asarray(new_data, dtype=np.float64)
    if new_data_arr.ndim == 1: # Reshape a single sample to be 2D
        new_data_arr = new_data_arr.reshape(1, -1)
    
    model: SVC = svm_results["model"]
    # In SVM, n_features is stored in model.n_features_in_
    if new_data_arr.shape[1] != model.n_features_in_:
        raise SparcnyxInvalidDataError(
            message=f"Shape mismatch: model was trained on {model.n_features_in_} features, "
                    f"but new data has {new_data_arr.shape[1]}."
        )

    # --- Preprocess and Predict ---
    scaled_new_data = new_data_arr
    if svm_results.get("scaler"):
        scaled_new_data = svm_results["scaler"].transform(scaled_new_data)
        
    predicted_labels = model.predict(scaled_new_data)
    predicted_probabilities = model.predict_proba(scaled_new_data)
    
    return predicted_labels, predicted_probabilities