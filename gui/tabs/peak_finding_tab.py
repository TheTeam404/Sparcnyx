# sparcnyx/gui/tabs/peak_finding_tab.py

"""
Defines the UI and logic for the Peak Finding tab.

This module contains `PeakFindingTab`, a widget that allows users to apply a
peak detection algorithm to a processed spectrum, adjust its parameters in
real-time, and view the results both graphically on a plot and in a sortable table.
"""
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QTableView,
    QMessageBox, QSplitter, QHeaderView
)
from PyQt5.QtCore import pyqtSignal, Qt
from PyQt5.QtGui import QStandardItemModel, QStandardItem

# Assuming project structure for imports
from core.spectrum_data import SpectrumData
from analysis.peak_detection import find_spectral_peaks
from gui.widgets.spectrum_plot_widget import SpectrumPlotWidget
from gui.widgets.parameter_spinbox_slider import ParameterSpinBoxSlider


class PeakFindingTab(QWidget):
    """
    The widget for the "Peak Finding" tab.
    """
    # Signal emitted when a new list of peaks has been generated.
    # The payload will be the list of peak dictionaries.
    peak_list_generated = pyqtSignal(list)
    # Signal to report a status message to the main window's status bar
    status_message_requested = pyqtSignal(str, int)

    def __init__(self, parent: QWidget = None):
        super().__init__(parent)
        
        self._processed_spectrum: SpectrumData | None = None
        self._peak_list: list = []

        # --- Main Layout (Splitter) ---
        main_splitter = QSplitter(Qt.Horizontal, self)
        
        # --- Left Side: Control Panel ---
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setSpacing(10)

        # 1. Parameters Group
        params_group = QGroupBox("Peak Detection Parameters")
        params_layout = QVBoxLayout(params_group)
        
        # NOTE: The ranges for these sliders should be relative (0-1) when the data
        # is normalized, or absolute if the data is not. We will need a mechanism
        # to update these ranges based on the loaded spectrum's intensity range.
        self.height_param = ParameterSpinBoxSlider("Min Height", 0.0, 1.0, 0.1, 0.01)
        self.prominence_param = ParameterSpinBoxSlider("Min Prominence", 0.0, 1.0, 0.05, 0.01)
        # Width is in data points (indices)
        self.width_param = ParameterSpinBoxSlider("Min Width (pts)", 1.0, 100.0, 5.0, 1.0)
        
        params_layout.addWidget(self.height_param)
        params_layout.addWidget(self.prominence_param)
        params_layout.addWidget(self.width_param)
        
        control_layout.addWidget(params_group)
        control_layout.addStretch()

        # --- Right Side: Results (Plot and Table) ---
        results_splitter = QSplitter(Qt.Vertical, self)
        
        self.plot_widget = SpectrumPlotWidget()
        
        # 2. Results Table Group
        table_group = QGroupBox("Detected Peaks")
        table_layout = QVBoxLayout(table_group)
        
        self.peaks_table_view = QTableView()
        self.peaks_table_view.setSortingEnabled(True)
        self.peaks_table_view.setAlternatingRowColors(True)
        self.peaks_table_model = QStandardItemModel()
        self.peaks_table_view.setModel(self.peaks_table_model)
        
        table_layout.addWidget(self.peaks_table_view)

        # --- Assembly ---
        results_splitter.addWidget(self.plot_widget)
        results_splitter.addWidget(table_group)
        results_splitter.setSizes([600, 300]) # Give more space to the plot initially

        main_splitter.addWidget(control_panel)
        main_splitter.addWidget(results_splitter)
        main_splitter.setSizes([400, 800])
        
        top_level_layout = QVBoxLayout(self)
        top_level_layout.addWidget(main_splitter)
        
        self._connect_signals()
        
    def _connect_signals(self):
        """Connect all parameter widgets to the peak finding logic."""
        self.height_param.valueChanged.connect(self._run_peak_finding)
        self.prominence_param.valueChanged.connect(self._run_peak_finding)
        self.width_param.valueChanged.connect(self._run_peak_finding)

    def set_processed_spectrum(self, spectrum: SpectrumData):
        """
        Public method for the main controller to set the processed spectrum
        that will be analyzed.
        """
        if not spectrum:
            return
        
        self._processed_spectrum = spectrum
        
        # Update parameter slider ranges based on the new spectrum's intensity
        max_intensity = self._processed_spectrum.intensity.max()
        self.height_param.spinbox.setRange(0.0, max_intensity)
        self.prominence_param.spinbox.setRange(0.0, max_intensity)
        # Set default values relative to the new intensity range
        self.height_param.setValue(max_intensity * 0.1)
        self.prominence_param.setValue(max_intensity * 0.05)
        
        # Plot the spectrum and run the initial peak finding
        self.plot_widget.clear_plot()
        self.plot_widget.plot_spectrum(self._processed_spectrum, "Processed Spectrum")
        self._run_peak_finding()

    def _run_peak_finding(self):
        """
        Executes the peak finding algorithm with the current UI parameters and
        updates the plot and table.
        """
        if self._processed_spectrum is None:
            return
            
        try:
            self._peak_list = find_spectral_peaks(
                x=self._processed_spectrum.wavelength,
                y=self._processed_spectrum.intensity,
                height=self.height_param.value(),
                prominence=self.prominence_param.value(),
                width=self.width_param.value()
            )
            self._update_plot_with_peaks()
            self._update_peaks_table()
            
            # Notify the application that a new list is available
            self.peak_list_generated.emit(self._peak_list)
            self.status_message_requested.emit(f"Found {len(self._peak_list)} peaks.", 3000)

        except Exception as e:
            QMessageBox.critical(self, "Peak Finding Error", f"An error occurred: {e}")

    def _update_plot_with_peaks(self):
        """
        Clears old peak markers and draws new ones on the plot.
        """
        # First, ensure the main spectrum is plotted
        self.plot_widget.plot_spectrum(self._processed_spectrum, "Processed Spectrum")
        
        if self._peak_list:
            peak_x = [p['x_position'] for p in self._peak_list]
            peak_y = [p['height'] for p in self._peak_list]
            
            # TODO: Add a dedicated method to SpectrumPlotWidget for scatter overlays
            # For now, we plot directly on the axes.
            if self.plot_widget._plot_elements.get("peaks"):
                self.plot_widget._plot_elements["peaks"].remove()
            
            scatter, = self.plot_widget.axes.plot(peak_x, peak_y,
                                                  marker='x', color='red',
                                                  linestyle='None', label='Detected Peaks')
            self.plot_widget._plot_elements["peaks"] = scatter
        
        self.plot_widget.axes.legend()
        self.plot_widget.canvas.draw_idle()

    def _update_peaks_table(self):
        """
        Repopulates the results table with the latest list of found peaks.
        """
        self.peaks_table_model.clear()
        headers = ["Position", "Height", "Prominence", "Width (pts)"]
        self.peaks_table_model.setHorizontalHeaderLabels(headers)
        
        for peak in self._peak_list:
            pos_item = QStandardItem(f"{peak['x_position']:.2f}")
            height_item = QStandardItem(f"{peak['height']:.2f}")
            prom_item = QStandardItem(f"{peak['prominence']:.2f}")
            width_item = QStandardItem(f"{peak['width']:.2f}")
            
            self.peaks_table_model.appendRow([pos_item, height_item, prom_item, width_item])
            
        self.peaks_table_view.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)