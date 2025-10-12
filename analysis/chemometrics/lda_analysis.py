# sparcnyx/analysis/chemometrics/lda_analysis.py

"""
Linear Discriminant Analysis (LDA) for Supervised Classification and Dimensionality Reduction.

This module provides the core functionality for performing LDA on a spectral
dataset. LDA is a supervised learning technique that finds a linear combination
of features that best separates two or more classes. It projects the data onto
a lower-dimensional space with the goal of maximizing the ratio of between-class
variance to within-class variance.

This implementation handles necessary data scaling, wraps the robust
`sklearn.discriminant_analysis.LinearDiscriminantAnalysis` class, and returns a
comprehensive set of results for model interpretation and visualization.
"""

from typing import Any, Dict, List, Literal, Optional, Union, Tuple

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

# Assuming project structure for imports
from core.errors import SparcnyxInvalidDataError, SparcnyxProcessingError

# Type alias for numeric arrays for enhanced readability
NumericArray = Union[np.ndarray, List[List[float]]]
LabelArray = Union[np.ndarray, List[Any]]
ScalingMethod = Literal["None", "Mean Center", "Auto-scale"]
SolverType = Literal["svd", "lsqr", "eigen"]
ShrinkageType = Union[Literal["auto"], float, None]


def perform_lda(
    data: NumericArray,
    labels: LabelArray,
    n_components: Optional[int] = None,
    scaling: ScalingMethod = "Auto-scale",
    solver: SolverType = "svd",
    shrinkage: ShrinkageType = None,
) -> Dict[str, Any]:
    """
    Performs Linear Discriminant Analysis on a spectral dataset.

    Args:
        data: A 2D NumPy array where rows are samples and columns are features.
        labels: A 1D array of class labels for each sample.
        n_components: The number of discriminant components to compute.
                      If None, it defaults to `min(n_classes - 1, n_features)`.
        scaling: The data scaling method to apply before LDA.
        solver: The solver to use.
                - 'svd': Singular Value Decomposition. Recommended for data with a large
                  number of features. Does not support shrinkage.
                - 'lsqr': Least Squares solution. Can be combined with shrinkage.
                - 'eigen': Eigenvalue decomposition. Can be combined with shrinkage.
        shrinkage: Shrinkage parameter (0 to 1). Can improve estimation in high-
                   dimensional cases. 'auto' enables automatic shrinkage using the
                   Ledoit-Wolf lemma. Only used with 'lsqr' and 'eigen' solvers.

    Returns:
        A dictionary containing the complete results of the LDA model:
        - `x_transformed`: The data projected onto the discriminant components.
        - `explained_variance_ratio`: The percentage of variance explained by each component.
        - `coefficients`: The weights of the linear discriminant functions.
        - `intercepts`: The intercepts of the linear discriminant functions.
        - `classes`: The unique class labels known by the model.
        - `model`: The fitted `sklearn.discriminant_analysis.LinearDiscriminantAnalysis` object.
        - `scaler`: The fitted `sklearn.preprocessing.StandardScaler` object.

    Raises:
        SparcnyxInvalidDataError: For invalid inputs or mismatched shapes.
        SparcnyxProcessingError: If the LDA fitting process fails.
    """
    # --- Input Validation ---
    data_arr = np.asarray(data, dtype=np.float64)
    labels_arr = np.asarray(labels)

    if data_arr.ndim != 2:
        raise SparcnyxInvalidDataError(
            message=f"Input data must be 2D, but got {data_arr.ndim} dimensions."
        )

    n_samples, n_features = data_arr.shape
    if n_samples != len(labels_arr):
        raise SparcnyxInvalidDataError(
            message=f"Shape mismatch: data has {n_samples} samples, but labels have {len(labels_arr)}."
        )

    unique_labels, counts = np.unique(labels_arr, return_counts=True)
    n_classes = len(unique_labels)
    if n_classes < 2:
        raise SparcnyxInvalidDataError(
            message=f"LDA requires at least 2 distinct classes, but found {n_classes}."
        )

    # LDA requires that the number of samples in the smallest class is > 1 for 'eigen'/'lsqr'
    if solver in ["eigen", "lsqr"] and np.min(counts) < 2:
        raise SparcnyxInvalidDataError(
            message=f"The '{solver}' solver requires at least 2 samples for each class."
        )

    max_components = min(n_classes - 1, n_features)
    if n_components is not None and not (0 < n_components <= max_components):
        raise SparcnyxInvalidDataError(
            parameter="n_components", value=n_components,
            expected_range=f"Must be an integer between 1 and {max_components}."
        )
    
    if solver == 'svd' and shrinkage is not None:
        raise SparcnyxInvalidDataError("Shrinkage is not supported for the 'svd' solver.")

    # --- Data Preprocessing ---
    scaler = None
    scaled_data = data_arr.copy()
    if scaling != "None":
        scale_with_std = (scaling == "Auto-scale")
        scaler = StandardScaler(with_mean=True, with_std=scale_with_std)
        scaled_data = scaler.fit_transform(scaled_data)

    # --- LDA Computation ---
    try:
        lda_model = LinearDiscriminantAnalysis(
            n_components=n_components,
            solver=solver,
            shrinkage=shrinkage
        )
        # Fit the model and transform the data in one step
        x_transformed = lda_model.fit_transform(scaled_data, labels_arr)

    except np.linalg.LinAlgError as e:
        raise SparcnyxProcessingError(
            step_name="LDA Computation",
            message=f"A linear algebra error occurred during LDA fitting. This can happen "
                    f"if features are perfectly collinear. Try using the 'svd' solver "
                    f"or applying shrinkage. Original error: {e}"
        ) from e
    except Exception as e:
        raise SparcnyxProcessingError(
            step_name="LDA Computation",
            message=f"An unexpected error occurred during LDA fitting: {e}"
        ) from e

    # --- Structure Results ---
    return {
        "x_transformed": x_transformed,
        "explained_variance_ratio": lda_model.explained_variance_ratio_,
        "coefficients": lda_model.coef_,
        "intercepts": lda_model.intercept_,
        "classes": lda_model.classes_,
        "model": lda_model,
        "scaler": scaler,
    }


def predict_lda(
    lda_results: Dict[str, Any],
    new_data: NumericArray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predicts class labels for new data using a trained LDA model.

    Args:
        lda_results: The results dictionary returned by `perform_lda`.
        new_data: A 2D array of new samples to predict (n_new_samples x n_features).

    Returns:
        A tuple containing:
        - `predicted_labels`: The predicted class labels for each new sample.
        - `predicted_probabilities`: The posterior probabilities for each class.
    """
    # --- Input Validation ---
    if "model" not in lda_results:
        raise SparcnyxInvalidDataError(
            message="The `lda_results` dictionary is missing the 'model' component."
        )

    new_data_arr = np.asarray(new_data, dtype=np.float64)
    if new_data_arr.ndim == 1: # Reshape a single sample to be 2D
        new_data_arr = new_data_arr.reshape(1, -1)
    
    model = lda_results["model"]
    if new_data_arr.shape[1] != model.coef_.shape[1]:
        raise SparcnyxInvalidDataError(
            message=f"Shape mismatch: model was trained on {model.coef_.shape[1]} features, "
                    f"but new data has {new_data_arr.shape[1]}."
        )

    # --- Preprocess and Predict ---
    scaled_new_data = new_data_arr
    if lda_results.get("scaler"):
        scaled_new_data = lda_results["scaler"].transform(scaled_new_data)
        
    predicted_labels = model.predict(scaled_new_data)
    predicted_probabilities = model.predict_proba(scaled_new_data)
    
    return predicted_labels, predicted_probabilities
