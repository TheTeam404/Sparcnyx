# sparcnyx/gui/dialogs/roi_selection_dialog.py

"""
Defines a dialog for interactively selecting Regions of Interest (ROI) on a spectrum plot.

This module contains `ROISelectionDialog`, a QDialog that allows a user to
visually select one or more horizontal ranges on a spectral plot. This is
primarily used for methods like Polynomial Baseline Correction, where the fit
should only be applied to specific baseline regions.
"""

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QDialogButtonBox,
    QListView, QAbstractItemView, QMessageBox
)
from PyQt5.QtCore import QStringListModel
from matplotlib.widgets import SpanSelector

# Assuming project structure for imports
from core.spectrum_data import SpectrumData
from gui.widgets.spectrum_plot_widget import SpectrumPlotWidget


class ROISelectionDialog(QDialog):
    """
    A dialog for interactively selecting one or more regions of interest (ROIs).
    """

    def __init__(self, spectrum_data: SpectrumData, parent=None):
        super().__init__(parent)

        if not spectrum_data:
            raise ValueError("ROISelectionDialog requires a valid SpectrumData object.")

        self.spectrum_data = spectrum_data
        self._rois = [] # List to store (xmin, xmax) tuples
        self._roi_spans = [] # List to store matplotlib axvspan objects for visualization

        self.setWindowTitle("Select Region(s) of Interest (ROI)")
        self.setMinimumSize(800, 600)

        # --- Layouts ---
        main_layout = QVBoxLayout(self)
        content_layout = QHBoxLayout()

        # --- Left Side: Plot Widget ---
        self.plot_widget = SpectrumPlotWidget()
        self.plot_widget.plot_spectrum(self.spectrum_data, "Select regions on this plot")

        # --- Right Side: Controls and ROI List ---
        controls_layout = QVBoxLayout()
        self.roi_list_view = QListView()
        self.roi_list_view.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.roi_list_model = QStringListModel()
        self.roi_list_view.setModel(self.roi_list_model)
        
        button_layout = QHBoxLayout()
        self.remove_button = QPushButton("Remove Selected")
        button_layout.addWidget(self.remove_button)
        button_layout.addStretch()

        controls_layout.addWidget(self.roi_list_view)
        controls_layout.addLayout(button_layout)

        # --- Bottom Buttons ---
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)

        # --- Assembly ---
        content_layout.addWidget(self.plot_widget, 3) # Give plot more space
        content_layout.addLayout(controls_layout, 1)
        main_layout.addLayout(content_layout)
        main_layout.addWidget(button_box)

        # --- Matplotlib Span Selector ---
        # This is the core interactive element.
        self.span_selector = SpanSelector(
            self.plot_widget.axes,
            self._on_span_selected,
            'horizontal',
            useblit=True, # For performance
            props=dict(alpha=0.3, facecolor='green'),
            interactive=True,
            drag_from_anywhere=True
        )

        # --- Connections ---
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        self.remove_button.clicked.connect(self._remove_selected_roi)

    def _on_span_selected(self, xmin: float, xmax: float):
        """
        Callback function executed when the user drags a region on the plot.
        """
        # Add the selected region to our internal list
        new_roi = (round(xmin, 4), round(xmax, 4))
        self._rois.append(new_roi)
        
        # Add a visual span to the plot to highlight the region
        span = self.plot_widget.axes.axvspan(xmin, xmax, alpha=0.3, color='blue')
        self._roi_spans.append(span)
        self.plot_widget.canvas.draw_idle()
        
        # Update the QListView
        self._update_roi_list_view()

    def _update_roi_list_view(self):
        """Refreshes the QListView to show the current list of ROIs."""
        roi_strings = [f"[{roi[0]:.2f}  -  {roi[1]:.2f}]" for roi in self._rois]
        self.roi_list_model.setStringList(roi_strings)

    def _remove_selected_roi(self):
        """Removes the ROI selected in the QListView."""
        selected_indexes = self.roi_list_view.selectedIndexes()
        if not selected_indexes:
            QMessageBox.warning(self, "No Selection", "Please select an ROI from the list to remove.")
            return

        # Get the row of the first selected item
        row_to_remove = selected_indexes[0].row()

        # Remove from our internal data list
        del self._rois[row_to_remove]
        
        # Remove the visual span from the plot
        span_to_remove = self._roi_spans.pop(row_to_remove)
        span_to_remove.remove()
        self.plot_widget.canvas.draw_idle()

        # Update the list view
        self._update_roi_list_view()

    def get_selected_rois(self) -> list[tuple[float, float]]:
        """
        Public method to be called after the dialog is accepted.

        Returns:
            A list of tuples, where each tuple is (xmin, xmax) for a selected region.
        """
        # Sort the ROIs by their starting wavelength before returning
        return sorted(self._rois, key=lambda x: x[0])