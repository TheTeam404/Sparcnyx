"""
Manages the sequence and state of preprocessing operations.

This module defines the core classes for creating, managing, and applying a
sequential pipeline of preprocessing steps to spectral data. It is designed to
be the backbone of the interactive preprocessing workflow, with full support for
adding, removing, reordering, and modifying steps, including a robust
undo/redo system.

Classes:
- PreprocessingStep: A container for a single processing function and its
  associated parameters.
- PreprocessingPipeline: Manages a list of PreprocessingStep objects, applies
  them sequentially to a SpectrumData object, and maintains a history of
  all modifications for undo/redo functionality.
"""

import uuid
import copy
from typing import Any, Callable, Dict, List, Optional

import numpy as np

# Assuming project structure for imports
from core.spectrum_data import SpectrumData
from core.errors import SparcnyxInvalidDataError, SparcnyxProcessingError


class PreprocessingStep:
    """
    Represents a single, configurable step in the preprocessing pipeline.

    This class encapsulates a processing function, its parameters, a unique
    identifier, and a user-friendly name. It acts as a self-contained unit
    of work within the pipeline.
    """
    def __init__(self,
                 func: Callable[..., np.ndarray],
                 params: Dict[str, Any],
                 name: str,
                 step_id: Optional[str] = None):
        """
        Initializes a PreprocessingStep.

        Args:
            func: The processing function to be executed (e.g., als_baseline).
            params: A dictionary of parameters to pass to the function.
            name: A human-readable name for this step (e.g., "ALS Baseline").
            step_id: A unique identifier for the step. If None, one will be generated.
        """
        if not callable(func):
            raise SparcnyxInvalidDataError(parameter="func", message="Function must be callable.")
        
        self.step_id = step_id or str(uuid.uuid4())
        self.func = func
        self.params = params
        self.name = name

    def apply(self, spectrum_data: SpectrumData) -> SpectrumData:
        """
        Applies the processing function to a SpectrumData object.

        Args:
            spectrum_data: The input SpectrumData object.

        Returns:
            A new SpectrumData object with the processed intensity data.

        Raises:
            SparcnyxProcessingError: If the underlying function fails.
        """
        try:
            # Prepare arguments for the function call. Most functions take `y`,
            # but some might need `x` as well (e.g., polynomial_baseline).
            func_args = {}
            if 'y' in self.func.__code__.co_varnames:
                func_args['y'] = spectrum_data.intensity
            if 'x' in self.func.__code__.co_varnames:
                func_args['x'] = spectrum_data.wavelength

            # Apply the function with its stored parameters
            processed_intensity = self.func(**func_args, **self.params)
            
            # Return a new SpectrumData object, preserving original metadata
            return SpectrumData(
                wavelength=spectrum_data.wavelength,
                intensity=processed_intensity,
                label=spectrum_data.label,
                acquisition_time=spectrum_data.acquisition_time,
                metadata=copy.deepcopy(spectrum_data.get_metadata())
            )
        except SparcnyxInvalidDataError as e:
            # Re-raise with more context
            raise SparcnyxProcessingError(
                step_name=self.name,
                message=f"Invalid parameters for step '{self.name}': {e.message}"
            ) from e
        except Exception as e:
            # Catch any other unexpected errors from the processing function
            raise SparcnyxProcessingError(
                step_name=self.name,
                message=f"Execution failed for step '{self.name}': {e}"
            ) from e

    def __repr__(self) -> str:
        return f"PreprocessingStep(id={self.step_id}, name='{self.name}', params={self.params})"


class PreprocessingPipeline:
    """
    Manages and applies a sequence of preprocessing steps.

    This class is the core engine for the preprocessing workflow. It maintains the
    original data, a list of steps, and a history of changes to support robust
    undo and redo operations. The pipeline is immutable with respect to the
    original data; applying the pipeline always yields a new SpectrumData object.
    """

    def __init__(self, original_spectrum: SpectrumData):
        """
        Initializes the pipeline with a source SpectrumData object.

        Args:
            original_spectrum: The raw, unmodified SpectrumData to be processed.
        """
        if not isinstance(original_spectrum, SpectrumData):
            raise SparcnyxInvalidDataError(
                parameter="original_spectrum",
                message="Pipeline must be initialized with a valid SpectrumData object."
            )
        self._original_spectrum = original_spectrum
        self._steps: List[PreprocessingStep] = []
        
        # State for caching results
        self._dirty = True
        self._cached_result: Optional[SpectrumData] = None

        # State for undo/redo functionality
        self._history: List[List[PreprocessingStep]] = [[]]
        self._history_index: int = 0

    def _record_state(self):
        """Saves the current state of the steps list to the history for undo/redo."""
        self._dirty = True # Any change invalidates the cache
        # If we are not at the end of history, truncate the future
        if self._history_index < len(self._history) - 1:
            self._history = self._history[:self._history_index + 1]
        
        # Deepcopy the steps to ensure history is not mutable
        current_state = copy.deepcopy(self._steps)
        self._history.append(current_state)
        self._history_index += 1

    def undo(self):
        """Reverts the pipeline to the previous state in its history."""
        if self.can_undo:
            self._dirty = True
            self._history_index -= 1
            self._steps = copy.deepcopy(self._history[self._history_index])

    def redo(self):
        """Re-applies a state that was previously undone."""
        if self.can_redo:
            self._dirty = True
            self._history_index += 1
            self._steps = copy.deepcopy(self._history[self._history_index])

    @property
    def can_undo(self) -> bool:
        """Returns True if there is a previous state to revert to."""
        return self._history_index > 0

    @property
    def can_redo(self) -> bool:
        """Returns True if there is a future state to re-apply."""
        return self._history_index < len(self._history) - 1

    @property
    def steps(self) -> List[PreprocessingStep]:
        """Returns a read-only copy of the current steps in the pipeline."""
        return copy.deepcopy(self._steps)

    def add_step(self, step: PreprocessingStep, index: Optional[int] = None):
        """
        Adds a new preprocessing step to the pipeline.

        Args:
            step: The PreprocessingStep object to add.
            index: The position at which to insert the step. If None, appends to the end.
        """
        if index is None:
            self._steps.append(step)
        else:
            self._steps.insert(index, step)
        self._record_state()

    def remove_step(self, step_id: str):
        """
        Removes a step from the pipeline by its unique ID.

        Args:
            step_id: The ID of the step to remove.
        """
        self._steps = [s for s in self._steps if s.step_id != step_id]
        self._record_state()
    
    def update_step_params(self, step_id: str, new_params: Dict[str, Any]):
        """
        Updates the parameters of an existing step.

        Args:
            step_id: The ID of the step to update.
            new_params: A dictionary of new parameters for the step.
        """
        step_found = False
        for step in self._steps:
            if step.step_id == step_id:
                step.params.update(new_params)
                step_found = True
                break
        if step_found:
            self._record_state()
            
    def clear(self):
        """Removes all steps from the pipeline."""
        self._steps.clear()
        self._record_state()

    def apply(self) -> SpectrumData:
        """
        Executes the entire pipeline sequentially.

        Starts with the original, raw spectrum and applies each step in order.
        Caches the result for efficiency; re-computes only if the pipeline
        has been modified.

        Returns:
            A new SpectrumData object representing the fully processed spectrum.
        
        Raises:
            SparcnyxProcessingError: If any step in the pipeline fails.
        """
        if not self._dirty and self._cached_result is not None:
            return self._cached_result

        if not self._steps:
            # If pipeline is empty, return the original spectrum
            return self._original_spectrum

        # Start with a fresh copy of the original data for processing
        current_spectrum = copy.deepcopy(self._original_spectrum)

        for i, step in enumerate(self._steps):
            try:
                current_spectrum = step.apply(current_spectrum)
            except SparcnyxProcessingError as e:
                # Add context about which step failed and re-raise
                raise SparcnyxProcessingError(
                    step_name=e.step_name or step.name,
                    message=f"Error in pipeline at step {i+1} ('{step.name}'): {e.message}"
                ) from e
        
        # Cache the successful result and mark as clean
        self._cached_result = current_spectrum
        self._dirty = False
        
        return self._cached_result

    def __len__(self) -> int:
        return len(self._steps)

    def __repr__(self) -> str:
        steps_repr = "\n  ".join(repr(step) for step in self._steps)
        return f"PreprocessingPipeline(steps=[\n  {steps_repr}\n])"