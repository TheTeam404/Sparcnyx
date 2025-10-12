# sparcnyx/analysis/chemometrics/ann_analysis.py

"""
Artificial Neural Network (ANN) Classifier (Multi-layer Perceptron).

This module provides the core functionality for training a Multi-layer Perceptron
(MLP) classifier on spectral data. ANNs are powerful non-linear models that can
capture complex relationships between spectral features and class labels,
making them highly effective for high-dimensional spectroscopic data.

This implementation wraps the robust `sklearn.neural_network.MLPClassifier`
class, handling data scaling and exposing key hyperparameters like network
structure, activation function, and regularization (Alpha). It is designed to
provide a comprehensive output for training diagnostics and prediction.
"""

from typing import Any, Dict, List, Literal, Tuple, Union

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# Assuming project structure for imports
from core.errors import SparcnyxInvalidDataError, SparcnyxProcessingError

# Type alias for numeric arrays for enhanced readability
NumericArray = Union[np.ndarray, List[List[float]]]
LabelArray = Union[np.ndarray, List[Any]]
ScalingMethod = Literal["None", "Mean Center", "Auto-scale"]
ActivationType = Literal["identity", "logistic", "tanh", "relu"]
SolverType = Literal["lbfgs", "sgd", "adam"]


def perform_ann(
    data: NumericArray,
    labels: LabelArray,
    hidden_layer_sizes: Tuple[int, ...] = (100,),
    scaling: ScalingMethod = "Auto-scale",
    activation: ActivationType = "relu",
    solver: SolverType = "adam",
    alpha: float = 0.0001,
    max_iter: int = 200,
    random_state: int = 42, # Ensure reproducibility
) -> Dict[str, Any]:
    """
    Trains an Artificial Neural Network (MLPClassifier) on a spectral dataset.

    Args:
        data: A 2D NumPy array where rows are samples and columns are features.
        labels: A 1D array of class labels for each sample.
        hidden_layer_sizes: A tuple defining the network architecture (e.g., (100, 50)
                            means two hidden layers with 100 and 50 neurons, respectively).
        scaling: The data scaling method to apply before training.
        activation: Activation function for the hidden layers.
        solver: The solver for weight optimization.
                - 'lbfgs': Quasi-Newton methods. Effective for small datasets.
                - 'sgd': Stochastic Gradient Descent.
                - 'adam': Stochastic Gradient Descent-based optimizer. Recommended default.
        alpha: L2 penalty (regularization term) parameter. Prevents overfitting.
        max_iter: Maximum number of iterations (epochs) to run the optimization.
        random_state: Seed for the random number generator for reproducibility.

    Returns:
        A dictionary containing the results and the trained model:
        - `model`: The fitted `sklearn.neural_network.MLPClassifier` object.
        - `scaler`: The fitted `sklearn.preprocessing.StandardScaler` object.
        - `classes`: The unique class labels known by the model.
        - `loss_curve`: The loss value computed at each iteration. Useful for diagnostics.
        - `n_iter`: Number of iterations the solver ran.

    Raises:
        SparcnyxInvalidDataError: For invalid inputs or mismatched shapes.
        SparcnyxProcessingError: If the ANN training process fails.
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
            message=f"ANN requires at least 2 distinct classes, but found {len(np.unique(labels_arr))}."
        )
    
    if alpha <= 0:
        raise SparcnyxInvalidDataError(parameter="alpha", value=alpha, expected_range="Must be a positive float.")
    
    if max_iter <= 0:
        raise SparcnyxInvalidDataError(parameter="max_iter", value=max_iter, expected_range="Must be a positive integer.")

    # --- Data Preprocessing ---
    scaler = None
    scaled_data = data_arr.copy()
    if scaling != "None":
        scale_with_std = (scaling == "Auto-scale")
        scaler = StandardScaler(with_mean=True, with_std=scale_with_std)
        scaled_data = scaler.fit_transform(scaled_data)

    # --- ANN Training ---
    try:
        ann_model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            alpha=alpha,
            max_iter=max_iter,
            random_state=random_state,
            # Ensure convergence warning is not treated as a hard error unless an exception is raised
            verbose=False,
        )
        ann_model.fit(scaled_data, labels_arr)

    except Exception as e:
        raise SparcnyxProcessingError(
            step_name="ANN Training (MLPClassifier)",
            message=f"An unexpected error occurred during ANN training: {e}"
        ) from e

    # --- Structure Results ---
    return {
        "model": ann_model,
        "scaler": scaler,
        "classes": ann_model.classes_,
        "loss_curve": np.array(ann_model.loss_curve_),
        "n_iter": ann_model.n_iter_
    }


def predict_ann(
    ann_results: Dict[str, Any],
    new_data: NumericArray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predicts class labels for new data using a trained ANN model.

    Args:
        ann_results: The results dictionary returned by `perform_ann`.
        new_data: A 2D array of new samples to predict (n_new_samples x n_features).

    Returns:
        A tuple containing:
        - `predicted_labels`: The predicted class labels for each new sample.
        - `predicted_probabilities`: The class probabilities for each new sample.
    """
    # --- Input Validation ---
    if "model" not in ann_results:
        raise SparcnyxInvalidDataError(
            message="The `ann_results` dictionary is missing the 'model' component."
        )

    new_data_arr = np.asarray(new_data, dtype=np.float64)
    if new_data_arr.ndim == 1: # Reshape a single sample to be 2D
        new_data_arr = new_data_arr.reshape(1, -1)
    
    model: MLPClassifier = ann_results["model"]
    # In MLPClassifier, n_features is stored in model.n_features_in_
    if new_data_arr.shape[1] != model.n_features_in_:
        raise SparcnyxInvalidDataError(
            message=f"Shape mismatch: model was trained on {model.n_features_in_} features, "
                    f"but new data has {new_data_arr.shape[1]}."
        )

    # --- Preprocess and Predict ---
    scaled_new_data = new_data_arr
    if ann_results.get("scaler"):
        scaled_new_data = ann_results["scaler"].transform(scaled_new_data)
        
    predicted_labels = model.predict(scaled_new_data)
    predicted_probabilities = model.predict_proba(scaled_new_data)
    
    return predicted_labels, predicted_probabilities