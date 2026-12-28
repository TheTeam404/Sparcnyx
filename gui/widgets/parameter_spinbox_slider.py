# sparcnyx/gui/widgets/parameter_spinbox_slider.py

"""
A custom composite widget combining a QDoubleSpinBox and a QSlider for intuitive
numerical parameter input.

This module defines `ParameterSpinBoxSlider`, a reusable widget that provides
both fine-grained control (spinbox) and coarse adjustment (slider) for a single
floating-point value. It is designed to simplify UI development by encapsulating
the synchronization logic and emitting a single, unified signal.
"""

from PyQt5.QtWidgets import (
    QWidget, QHBoxLayout, QDoubleSpinBox, QSlider, QLabel
)
from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot

class ParameterSpinBoxSlider(QWidget):
    """
    A synchronized spinbox and slider for floating-point parameter control.
    """
    # Signal emitted when the value is changed by either the spinbox or slider.
    # Emits the new floating-point value.
    valueChanged = pyqtSignal(float)

    def __init__(self,
                 label: str,
                 min_val: float,
                 max_val: float,
                 initial_val: float,
                 step: float = 0.1,
                 suffix: str = "",
                 parent: QWidget | None = None):
        """
        Initializes the ParameterSpinBoxSlider widget.

        Args:
            label: The text label to display next to the widget.
            min_val: The minimum value for the parameter.
            max_val: The maximum value for the parameter.
            initial_val: The starting value for the parameter.
            step: The single-step increment for the spinbox.
            suffix: A string to display after the value (e.g., " nm", " %").
            parent: The parent widget in the Qt hierarchy.
        """
        super().__init__(parent)
        
        if not min_val < max_val:
            raise ValueError("min_val must be less than max_val")
        
        self._min = min_val
        self._max = max_val
        self._step = step

        # --- Constants for Slider Precision ---
        # We use a large integer range for the slider to simulate float precision.
        self._SLIDER_RANGE = 1000

        # --- Widget Creation ---
        self.label = QLabel(f"{label}:")
        
        self.spinbox = QDoubleSpinBox()
        self.spinbox.setRange(self._min, self._max)
        self.spinbox.setSingleStep(self._step)
        self.spinbox.setSuffix(suffix)
        self.spinbox.setDecimals(self._calculate_decimals())
        self.spinbox.setFixedWidth(100) # For consistent layout

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, self._SLIDER_RANGE)

        # --- Layout ---
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)
        layout.addWidget(self.spinbox)
        layout.addWidget(self.slider)
        self.setLayout(layout)
        
        # --- Signal Connections ---
        self.spinbox.valueChanged.connect(self._on_spinbox_value_changed)
        self.slider.valueChanged.connect(self._on_slider_value_changed)
        
        # --- Set Initial Value ---
        # This must be done *after* connecting signals to ensure both widgets
        # are initialized to the correct state.
        self.setValue(initial_val)

    def _calculate_decimals(self) -> int:
        """Determines the appropriate number of decimals for the spinbox."""
        # A simple heuristic based on the step size
        if self._step >= 1:
            return 1
        # Count number of zeros after the decimal point
        step_str = f"{self._step:.10f}"
        return len(step_str.split('.')[1]) - len(step_str.split('.')[1].lstrip('0')) + 2


    @pyqtSlot(float)
    def _on_spinbox_value_changed(self, value: float):
        """Internal slot to handle changes from the spinbox."""
        # --- Synchronization Logic: Update Slider ---
        # Temporarily block signals from the slider to prevent a feedback loop.
        self.slider.blockSignals(True)
        slider_val = int(((value - self._min) / (self._max - self._min)) * self._SLIDER_RANGE)
        self.slider.setValue(slider_val)
        self.slider.blockSignals(False)
        
        # Emit the unified signal for external connections.
        self.valueChanged.emit(value)

    @pyqtSlot(int)
    def _on_slider_value_changed(self, slider_val: int):
        """Internal slot to handle changes from the slider."""
        # --- Synchronization Logic: Update Spinbox ---
        value = self._min + (slider_val / self._SLIDER_RANGE) * (self._max - self._min)
        
        # Temporarily block signals from the spinbox to prevent a feedback loop.
        self.spinbox.blockSignals(True)
        self.spinbox.setValue(value)
        self.spinbox.blockSignals(False)

        # Emit the unified signal for external connections.
        self.valueChanged.emit(value)

    # --- Public API ---
    
    def value(self) -> float:
        """
        Returns the current value of the parameter.

        Returns:
            The current float value from the spinbox.
        """
        return self.spinbox.value()

    @pyqtSlot(float)
    def setValue(self, value: float):
        """
        Programmatically sets the value of the widget.

        This will update both the spinbox and the slider.

        Args:
            value: The new float value to set.
        """
        # Set the spinbox value. This will trigger the `_on_spinbox_value_changed`
        # slot, which will in turn update the slider and emit the public signal.
        clamped_value = max(self._min, min(self._max, value))
        self.spinbox.setValue(clamped_value)

    def setEnabled(self, a0: bool):
        """
        Enables or disables the widget.
        """
        self.spinbox.setEnabled(a0)
        self.slider.setEnabled(a0)
        super().setEnabled(a0)