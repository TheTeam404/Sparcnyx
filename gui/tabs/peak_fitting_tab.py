# sparcnyx/gui/tabs/peak_fitting_tab.py

"""
Defines the UI and logic for the Peak Fitting tab.

This module contains `PeakFittingTab`, a sophisticated widget for performing
both manual and automated peak fitting on spectral data. It allows users to
select detected peaks, choose physical models, and launch fitting routines,
visualizing the results in real-time.
"""
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QTableView, QComboBox,
    QPushButton, QSplitter, QHeaderView, QFormLayout, QSpinBox, QDoubleSpinBox,
    QMessageBox, QRadioButton
)
from PyQt5.QtCore import pyqtSignal, Qt, QRunnable, QThreadPool, QObject
from PyQt5.QtGui import QStandardItemModel, QStandardItem

# Assuming project structure for imports
from core.spectrum_data import SpectrumData
from analysis.peak_fitting import fit_peaks_in_region, MODEL_REGISTRY
from analysis.auto_peak_fitting import AutoPeakFitter
from gui.widgets.spectrum_plot_widget import SpectrumPlotWidget
from gui.widgets.progress_dialog import ProgressDialog


# --- Worker for Automated Fitting ---
class AutoFitSignals(QObject):
    """Defines signals available from a running worker thread."""
    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(list) # Emits the ranked list of results
    error = pyqtSignal(str)

class AutoFitWorker(QRunnable):
    """Worker thread for running the auto peak fitter."""
    def __init__(self, x_data, y_data, min_p, max_p, models, uncert_m, uncert_v):
        super().__init__()
        self.signals = AutoFitSignals()
        self.fitter = AutoPeakFitter(x_data, y_data, self.signals.progress.emit)
        self.min_p, self.max_p = min_p, max_p
        self.models, self.uncert_m, self.uncert_v = models, uncert_m, uncert_v

    @pyqtSlot()
    def run(self):
        try:
            self.fitter.run(self.min_p, self.max_p, self.models, self.uncert_m, self.uncert_v)
            results = self.fitter.get_ranked_results()
            self.signals.finished.emit(results)
        except Exception as e:
            self.signals.error.emit(str(e))


class PeakFittingTab(QWidget):
    """
    The widget for the "Peak Fitting" tab.
    """
    fit_results_generated = pyqtSignal(dict)
    status_message_requested = pyqtSignal(str, int)

    def __init__(self, parent: QWidget = None):
        super().__init__(parent)
        
        self._processed_spectrum: SpectrumData | None = None
        self._peak_list: list = []
        self._current_fit_results: dict | None = None
        self.threadpool = QThreadPool()

        # --- Layouts ---
        main_splitter = QSplitter(Qt.Horizontal, self)
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        
        # --- Left Panel: Controls ---
        # 1. Peak Selection
        peak_sel_group = QGroupBox("1. Select Peaks for Fitting")
        peak_sel_layout = QVBoxLayout(peak_sel_group)
        self.peaks_table = QTableView()
        self.peaks_table.setSelectionMode(QTableView.ExtendedSelection)
        self.peaks_model = QStandardItemModel()
        self.peaks_table.setModel(self.peaks_model)
        peak_sel_layout.addWidget(self.peaks_table)

        # 2. Manual Fitting
        manual_fit_group = QGroupBox("2. Manual Fitting")
        manual_fit_layout = QFormLayout(manual_fit_group)
        self.model_combo = QComboBox()
        self.model_combo.addItems(MODEL_REGISTRY.keys())
        self.fit_button = QPushButton("Fit Selected Peak(s)")
        manual_fit_layout.addRow("Model for All Selected:", self.model_combo)
        manual_fit_layout.addRow(self.fit_button)

        # 3. Automated Fitting
        auto_fit_group = QGroupBox("3. High-Performance Automated Fitting")
        auto_fit_layout = QFormLayout(auto_fit_group)
        self.min_peaks_spin = QSpinBox()
        self.min_peaks_spin.setRange(1, 10)
        self.max_peaks_spin = QSpinBox()
        self.max_peaks_spin.setRange(1, 10)
        # TODO: Add checkboxes for model types
        self.uncertainty_combo = QComboBox()
        self.uncertainty_combo.addItems(["Estimate from Noise Floor", "Poisson", "Constant Absolute"])
        self.run_auto_fit_button = QPushButton("Find Best Fit")
        auto_fit_layout.addRow("Min/Max Peaks:", QHBoxLayout())
        auto_fit_layout.itemAt(2, QFormLayout.FieldRole).widget().addWidget(self.min_peaks_spin)
        auto_fit_layout.itemAt(2, QFormLayout.FieldRole).widget().addWidget(self.max_peaks_spin)
        auto_fit_layout.addRow("Uncertainty Model:", self.uncertainty_combo)
        auto_fit_layout.addRow(self.run_auto_fit_button)

        control_layout.addWidget(peak_sel_group)
        control_layout.addWidget(manual_fit_group)
        control_layout.addWidget(auto_fit_group)
        control_layout.addStretch()

        # --- Right Panel: Results ---
        results_splitter = QSplitter(Qt.Vertical, self)
        # Main plot and residual plot with shared X-axis
        self.plot_widget = SpectrumPlotWidget()
        self.residual_plot = SpectrumPlotWidget()
        self.plot_widget.axes.get_shared_x_axes().join(self.plot_widget.axes, self.residual_plot.axes)
        self.plot_widget.axes.set_xticklabels([]) # Hide x-labels on top plot
        self.residual_plot.set_labels("Wavelength (nm)", "Residual")

        fit_table_group = QGroupBox("Fit Results")
        fit_table_layout = QVBoxLayout(fit_table_group)
        self.fit_results_table = QTableView()
        self.fit_results_model = QStandardItemModel()
        self.fit_results_table.setModel(self.fit_results_model)
        fit_table_layout.addWidget(self.fit_results_table)

        # --- Assembly ---
        results_splitter.addWidget(self.plot_widget)
        results_splitter.addWidget(self.residual_plot)
        results_splitter.addWidget(fit_table_group)
        results_splitter.setSizes([400, 150, 250])

        main_splitter.addWidget(control_panel)
        main_splitter.addWidget(results_splitter)
        main_splitter.setSizes([450, 800])

        top_level_layout = QVBoxLayout(self)
        top_level_layout.addWidget(main_splitter)
        self._connect_signals()

    def _connect_signals(self):
        self.fit_button.clicked.connect(self._run_manual_fit)
        self.run_auto_fit_button.clicked.connect(self._run_auto_fit)

    def set_input_data(self, spectrum: SpectrumData, peak_list: list):
        """Public method to update the tab with new data to be fitted."""
        self._processed_spectrum = spectrum
        self._peak_list = peak_list
        self._populate_peaks_table()
        
        self.plot_widget.clear_plot()
        self.residual_plot.clear_plot()
        self.fit_results_model.clear()
        
        self.plot_widget.plot_spectrum(spectrum, "Processed Spectrum")
        # Plot initial peak markers
        if self._peak_list:
            peak_x = [p['x_position'] for p in self._peak_list]
            peak_y = [p['height'] for p in self._peak_list]
            self.plot_widget.axes.plot(peak_x, peak_y, marker='o', color='orange', 
                                       linestyle='None', label='Detected Peaks')
            self.plot_widget.axes.legend()
            self.plot_widget.canvas.draw_idle()

    def _populate_peaks_table(self):
        self.peaks_model.clear()
        self.peaks_model.setHorizontalHeaderLabels(["Position", "Height"])
        for peak in self._peak_list:
            pos_item = QStandardItem(f"{peak['x_position']:.2f}")
            height_item = QStandardItem(f"{peak['height']:.2f}")
            self.peaks_model.appendRow([pos_item, height_item])
        self.peaks_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

    def _get_roi_from_selection(self):
        """Determines the data region of interest from selected peaks."""
        if not self._processed_spectrum: return None, None, None
        
        indices = self.peaks_table.selectionModel().selectedRows()
        if not indices: return None, None, None

        selected_peaks = [self._peak_list[i.row()] for i in indices]
        
        min_wl = min(p['x_position'] - p['width']*5 for p in selected_peaks)
        max_wl = max(p['x_position'] + p['width']*5 for p in selected_peaks)

        x_full = self._processed_spectrum.wavelength
        y_full = self._processed_spectrum.intensity
        
        mask = (x_full >= min_wl) & (x_full <= max_wl)
        return x_full[mask], y_full[mask], selected_peaks

    def _run_manual_fit(self):
        x_roi, y_roi, selected_peaks = self._get_roi_from_selection()
        if x_roi is None:
            QMessageBox.warning(self, "Selection Error", "Please select one or more peaks from the table to fit.")
            return

        model_type = self.model_combo.currentText()
        model_types = [model_type] * len(selected_peaks)
        
        # TODO: Create a more sophisticated UI for initial guesses and bounds
        initial_guesses = []
        bounds_lower, bounds_upper = [], []
        for peak in selected_peaks:
            # Simple guesses for now
            amp, cen, width_pts = peak['height'], peak['x_position'], peak['width']
            width_wl = width_pts * abs(self._processed_spectrum.wavelength[1] - self._processed_spectrum.wavelength[0])
            
            initial_guesses.append([amp, cen, width_wl, width_wl, width_wl, 0.5][:MODEL_REGISTRY[model_type]['n_params']])
            bounds_lower.extend([0, cen-width_wl*2, 0, 0][:MODEL_REGISTRY[model_type]['n_params']])
            bounds_upper.extend([amp*2, cen+width_wl*2, width_wl*5, 1][:MODEL_REGISTRY[model_type]['n_params']])

        try:
            results = fit_peaks_in_region(x_roi, y_roi, initial_guesses, model_types, (bounds_lower, bounds_upper))
            self._update_results_display(x_roi, y_roi, results)
            self.fit_results_generated.emit(results)
        except Exception as e:
            QMessageBox.critical(self, "Fit Error", f"The fitting routine failed:\n{e}")

    def _run_auto_fit(self):
        # TODO: Select ROI for auto-fitting
        x_data, y_data = self._processed_spectrum.wavelength, self._processed_spectrum.intensity
        
        self.progress_dialog = ProgressDialog("Automated Fitting", "Searching for the best model...", self)
        
        worker = AutoFitWorker(x_data, y_data, self.min_peaks_spin.value(),
                               self.max_peaks_spin.value(), ['Gaussian', 'Lorentzian'],
                               self.uncertainty_combo.currentText().replace(" ", ""), 0.0)
        
        worker.signals.progress.connect(self.progress_dialog.update_progress)
        worker.signals.finished.connect(self._on_auto_fit_finished)
        worker.signals.error.connect(lambda e: QMessageBox.critical(self, "Auto-Fit Error", e))
        
        self.threadpool.start(worker)
        self.progress_dialog.exec_()
        
    def _on_auto_fit_finished(self, ranked_results):
        self.progress_dialog.force_close()
        if not ranked_results:
            QMessageBox.information(self, "Auto-Fit", "Automated fitting could not find a stable solution.")
            return
        
        best_result = ranked_results[0]
        # TODO: Show a table of ranked results and let user choose
        self._update_results_display(self._processed_spectrum.wavelength, self._processed_spectrum.intensity, best_result)
        self.fit_results_generated.emit(best_result)

    def _update_results_display(self, x_data, y_data, fit_results):
        # Plot raw data in region
        self.plot_widget.clear_plot()
        self.residual_plot.clear_plot()
        self.plot_widget.axes.plot(x_data, y_data, 'o', label='Data')
        
        # Plot composite fit
        self.plot_widget.axes.plot(x_data, fit_results['y_fit'], 'r-', label='Composite Fit')
        
        # Plot residuals
        self.residual_plot.axes.plot(x_data, fit_results['residuals'], 'g.')
        self.residual_plot.axes.axhline(0, color='grey', linestyle='--')
        
        self.plot_widget.axes.legend()
        self.plot_widget.canvas.draw_idle()
        self.residual_plot.canvas.draw_idle()
        
        # Update table
        self.fit_results_model.clear()
        headers = ["Parameter", "Value", "Uncertainty"]
        self.fit_results_model.setHorizontalHeaderLabels(headers)
        # TODO: Populate table with detailed parameters from fit_results