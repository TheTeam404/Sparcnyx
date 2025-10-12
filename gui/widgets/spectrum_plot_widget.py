# sparcnyx/gui/widgets/spectrum_plot_widget.py

"""
A high-performance, interactive, and reusable plotting widget for spectral data.

This module defines `SpectrumPlotWidget`, a custom QWidget that serves as the
primary data visualization component in Sparcnyx. It embeds a Matplotlib canvas
and provides a rich, high-level API for plotting spectra, overlays, and other
analytical results.

Key Features:
- Seamless integration of Matplotlib with a PyQt5 GUI.
- Theme-aware styling that adapts to the application's configuration (dark/light modes).
- Built-in interactive navigation (zoom, pan) via Matplotlib's toolbar.
- A clean, object-oriented API for plotting and managing different visual elements
  (e.g., raw spectrum, processed spectrum, baseline, peaks).
- Performance-oriented design to handle large datasets smoothly.
"""

import matplotlib
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PyQt5.QtWidgets import QWidget, QVBoxLayout
from PyQt5.QtCore import QSize

# Ensure the backend is set correctly for PyQt5
matplotlib.use('Qt5Agg')

# Assuming project structure for imports
from core.spectrum_data import SpectrumData
from config import (
    DEFAULT_THEME, DEFAULT_PLOT_DPI, DEFAULT_LINE_COLOR,
    DEFAULT_BG_COLOR_DARK, DEFAULT_BG_COLOR_LIGHT, DEFAULT_GRID_COLOR
)


class SpectrumPlotWidget(QWidget):
    """
    A custom widget that displays spectral data on a Matplotlib canvas.
    """
    from typing import Optional

    def __init__(self, parent: Optional[QWidget] = None):
        """
        Initializes the plotting widget.

        Args:
            parent: The parent widget in the Qt hierarchy.
        """
        super().__init__(parent)

        # --- Matplotlib Figure and Canvas Setup ---
        self.figure = Figure(dpi=DEFAULT_PLOT_DPI)
        self.canvas = FigureCanvas(self.figure)
        self.axes = self.figure.add_subplot(111)

        # --- Navigation Toolbar ---
        # We create a custom toolbar to control its appearance and integration
        self.toolbar = NavigationToolbar(self.canvas, self)
        # Customize toolbar appearance if needed (e.g., hide unwanted buttons)
        self.toolbar.setIconSize(QSize(20, 20))

        # --- Layout ---
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0) # Use all available space
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        self.setLayout(layout)

        # --- Plotting State ---
        # Store references to plotted lines for easy updates/removal
        from typing import Dict, Optional
        from matplotlib.lines import Line2D

        self._plot_elements: Dict[str, Optional[Line2D]] = {
            "main_spectrum": None,
            "processed_spectrum": None,
            "baseline": None,
            "peaks": None,
            # Add more keys as needed (e.g., 'fit_curve', 'residuals')
        }

        # --- Initial Styling ---
        self.apply_theme(DEFAULT_THEME)

    def apply_theme(self, theme: str = 'dark'):
        """
        Applies a visual theme to the plot (dark or light).

        Args:
            theme: The theme name, either 'dark' or 'light'.
        """
        bg_color = DEFAULT_BG_COLOR_DARK if theme == 'dark' else DEFAULT_BG_COLOR_LIGHT
        # Use a slightly lighter/darker color for axes text than pure white/black
        text_color = '#d0d0d0' if theme == 'dark' else '#333333'

        self.figure.patch.set_facecolor(bg_color)
        self.axes.set_facecolor(bg_color)

        # Style axes lines and ticks
        self.axes.spines['bottom'].set_color(text_color)
        self.axes.spines['top'].set_color(text_color)
        self.axes.spines['left'].set_color(text_color)
        self.axes.spines['right'].set_color(text_color)
        self.axes.xaxis.label.set_color(text_color)
        self.axes.yaxis.label.set_color(text_color)
        self.axes.tick_params(axis='x', colors=text_color)
        self.axes.tick_params(axis='y', colors=text_color)

        # Style grid
        self.axes.grid(True, color=DEFAULT_GRID_COLOR, linestyle='--', linewidth=0.5)

        self.canvas.draw()

    def plot_spectrum(self, spectrum_data: SpectrumData, label: str = "Spectrum"):
        """
        Plots the main spectral data.

        This method clears any existing main spectrum and plots the new one.

        Args:
            spectrum_data: The SpectrumData object to plot.
            label: The legend label for the plot line.
        """
        # Remove the old line if it exists
        if self._plot_elements["main_spectrum"]:
            self._plot_elements["main_spectrum"].remove()

        line, = self.axes.plot(
            spectrum_data.wavelength,
            spectrum_data.intensity,
            color=DEFAULT_LINE_COLOR,
            linewidth=1.5,
            label=label
        )
        self._plot_elements["main_spectrum"] = line

        self.axes.set_xlabel("Wavelength (nm)")
        self.axes.set_ylabel("Intensity (a.u.)")
        self.axes.set_title(spectrum_data.label or "LIBS Spectrum")
        self.axes.legend()
        self.autoscale()

    def update_processed_spectrum(self, spectrum_data: SpectrumData, visible: bool = True):
        """
        Updates or adds an overlay for the processed spectrum.

        This is ideal for showing the real-time effect of preprocessing.

        Args:
            spectrum_data: The processed SpectrumData object.
            visible: Whether the overlay should be visible.
        """
        processed_line = self._plot_elements["processed_spectrum"]
        if processed_line:
            # Update existing line data for high performance
            processed_line.set_data(spectrum_data.wavelength, spectrum_data.intensity)
            processed_line.set_visible(visible)
        else:
            # Create the line if it doesn't exist
            line, = self.axes.plot(
                spectrum_data.wavelength,
                spectrum_data.intensity,
                color='#28a745', # A distinct "success" green
                linewidth=1.2,
                label="Processed",
                linestyle='-'
            )
            self._plot_elements["processed_spectrum"] = line

        self.axes.legend()
        self.canvas.draw_idle() # Use draw_idle for responsive UI updates

    def clear_plot(self):
        """
        Clears all data from the plot and resets the view.
        """
        self.axes.clear()
        self._plot_elements = {k: None for k in self._plot_elements}
        self.apply_theme() # Re-apply theme as clear() resets styles
        self.canvas.draw()

    def autoscale(self):
        """
        Rescales the plot axes to fit the currently visible data.
        """
        self.axes.relim()
        self.axes.autoscale_view()
        self.canvas.draw_idle()

    def set_title(self, title: str):
        """Sets the main title of the plot."""
        self.axes.set_title(title)
        self.canvas.draw_idle()

    def set_labels(self, x_label: str, y_label: str):
        """Sets the labels for the X and Y axes."""
        self.axes.set_xlabel(x_label)
        self.axes.set_ylabel(y_label)
        self.canvas.draw_idle()