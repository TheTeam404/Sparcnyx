# sparcnyx/gui/tabs/preprocessing_tab.py

"""
Defines the UI and logic for the Preprocessing tab.

This module contains `PreprocessingTab`, a widget that provides an interactive
environment for building, managing, and applying a multi-step preprocessing
pipeline to a selected spectrum.
"""

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QGroupBox, QListView,
    QComboBox, QFrame, QLabel, QFormLayout, QMessageBox, QSplitter
)
from PyQt5.QtCore import pyqtSignal, QItemSelectionModel, Qt
from PyQt5.QtGui import QStandardItemModel, QStandardItem

# Assuming project structure for imports
from sparcnyx.core.spectrum_data import SpectrumData
from sparcnyx.processing.preprocessing_pipeline import PreprocessingPipeline, PreprocessingStep
from sparcnyx.processing import baseline_correction as bc
from sparcnyx.processing import smoothing as sm
from sparcnyx.processing import normalization as norm
# from sparcnyx.processing.auto_preprocessing import AutoPreprocessor # For later worker implementation
from sparcnyx.gui.widgets.spectrum_plot_widget import SpectrumPlotWidget
from sparcnyx.gui.widgets.parameter_spinbox_slider import ParameterSpinBoxSlider


class PreprocessingTab(QWidget):
    """
    The widget for the "Preprocessing" tab.
    """
    # Signal to request the currently active spectrum from the main controller
    active_spectrum_requested = pyqtSignal()
    # Signal to report a status message to the main window's status bar
    status_message_requested = pyqtSignal(str, int)

    def __init__(self, parent: QWidget = None):
        super().__init__(parent)

        self._current_spectrum: SpectrumData | None = None
        self._pipeline: PreprocessingPipeline | None = None
        self._parameter_widgets = {}

        # --- Method Registry ---
        # This makes the UI dynamically extensible.
        self.METHOD_REGISTRY = {
            "Baseline Correction": {
                "ALS Baseline": {"func": bc.als_baseline, "params": {"lam": (1e4, 1e8), "p": (0.001, 0.1)}},
                "Polynomial": {"func": bc.polynomial_baseline, "params": {"order": (0, 10)}}, # ROI is interactive
            },
            "Smoothing": {
                "Savitzky-Golay": {"func": sm.savitzky_golay_smooth, "params": {"window_length": (3, 51, 2), "polyorder": (1, 10)}},
                "Gaussian Filter": {"func": sm.gaussian_smooth, "params": {"sigma": (0.1, 10.0)}},
            },
            "Normalization": {
                "Min-Max Scale": {"func": norm.min_max_scale, "params": {}},
                "Vector Normalize": {"func": norm.vector_normalize, "params": {}},
            }
        }
        
        # --- Main Layout (Splitter for resizable sections) ---
        main_splitter = QSplitter(Qt.Horizontal, self)
        
        # --- Left Side: Control Panel ---
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        control_layout.setSpacing(10)

        # 1. Add Step Group
        add_step_group = QGroupBox("1. Add New Step")
        add_step_layout = QFormLayout(add_step_group)
        self.category_combo = QComboBox()
        self.method_combo = QComboBox()
        self.add_step_button = QPushButton("Add Step to Pipeline")
        add_step_layout.addRow("Category:", self.category_combo)
        add_step_layout.addRow("Method:", self.method_combo)
        add_step_layout.addRow(self.add_step_button)

        # 2. Pipeline Management Group
        pipeline_group = QGroupBox("2. Current Pipeline")
        pipeline_layout = QVBoxLayout(pipeline_group)
        self.pipeline_view = QListView()
        self.pipeline_model = QStandardItemModel()
        self.pipeline_view.setModel(self.pipeline_model)
        pipeline_buttons_layout = QHBoxLayout()
        self.remove_step_button = QPushButton("Remove Selected")
        self.clear_pipeline_button = QPushButton("Clear All")
        pipeline_buttons_layout.addWidget(self.remove_step_button)
        pipeline_buttons_layout.addWidget(self.clear_pipeline_button)
        pipeline_layout.addWidget(self.pipeline_view)
        pipeline_layout.addLayout(pipeline_buttons_layout)

        # 3. Parameter Editor Group
        self.params_group = QGroupBox("3. Step Parameters")
        self.params_layout = QFormLayout(self.params_group)
        self.params_group.setEnabled(False) # Disabled until a step is selected
        
        control_layout.addWidget(add_step_group)
        control_layout.addWidget(pipeline_group)
        control_layout.addWidget(self.params_group)
        control_layout.addStretch()

        # --- Right Side: Plot ---
        self.plot_widget = SpectrumPlotWidget()
        
        # --- Assembly ---
        main_splitter.addWidget(control_panel)
        main_splitter.addWidget(self.plot_widget)
        main_splitter.setSizes([400, 800]) # Initial size ratio
        
        top_level_layout = QVBoxLayout(self)
        top_level_layout.addWidget(main_splitter)

        # --- Populate Combos and Connect Signals ---
        self._populate_category_combo()
        self._connect_signals()

    def _connect_signals(self):
        self.category_combo.currentTextChanged.connect(self._populate_method_combo)
        self.add_step_button.clicked.connect(self._handle_add_step)
        self.pipeline_view.selectionModel().selectionChanged.connect(self._handle_pipeline_selection_changed)
        self.remove_step_button.clicked.connect(self._handle_remove_step)
        self.clear_pipeline_button.clicked.connect(self._handle_clear_pipeline)

    def set_active_spectrum(self, spectrum: SpectrumData):
        """
        Public method for the main controller to set the currently active spectrum.
        This resets the tab and prepares it for a new analysis.
        """
        if not spectrum:
            return
        self._current_spectrum = spectrum
        self._pipeline = PreprocessingPipeline(self._current_spectrum)
        
        self.plot_widget.clear_plot()
        self.plot_widget.plot_spectrum(self._current_spectrum, label="Raw Spectrum")
        
        self._update_pipeline_view()
        self.status_message_requested.emit(f"Ready to preprocess '{spectrum.label}'.", 3000)

    def _populate_category_combo(self):
        self.category_combo.addItems(self.METHOD_REGISTRY.keys())
        # Manually trigger the first population of the method combo
        self._populate_method_combo(self.category_combo.currentText())

    def _populate_method_combo(self, category: str):
        self.method_combo.clear()
        if category in self.METHOD_REGISTRY:
            self.method_combo.addItems(self.METHOD_REGISTRY[category].keys())

    def _handle_add_step(self):
        if not self._pipeline:
            QMessageBox.warning(self, "No Spectrum", "Please select a spectrum to process first.")
            return

        category = self.category_combo.currentText()
        method_name = self.method_combo.currentText()
        method_info = self.METHOD_REGISTRY[category][method_name]
        
        # Create a step with default parameters
        default_params = {}
        for p_name, p_range in method_info["params"].items():
            default_params[p_name] = p_range[0] # Use min value as default

        step = PreprocessingStep(func=method_info["func"], params=default_params, name=method_name)
        self._pipeline.add_step(step)
        self._update_pipeline_view()
        self._run_pipeline()

    def _handle_remove_step(self):
        if not self._pipeline or not self.pipeline_view.selectionModel().hasSelection():
            return
        
        selected_index = self.pipeline_view.selectionModel().currentIndex().row()
        step_id_to_remove = self._pipeline.steps[selected_index].step_id
        
        self._pipeline.remove_step(step_id_to_remove)
        self._update_pipeline_view()
        self._run_pipeline()

    def _handle_clear_pipeline(self):
        if not self._pipeline:
            return
        self._pipeline.clear()
        self._update_pipeline_view()
        self._run_pipeline()

    def _update_pipeline_view(self):
        self.pipeline_model.clear()
        if self._pipeline:
            for i, step in enumerate(self._pipeline.steps):
                item = QStandardItem(f"{i+1}. {step.name}")
                item.setEditable(False)
                item.setData(step.step_id, Qt.UserRole) # Store ID for later retrieval
                self.pipeline_model.appendRow(item)
    
    def _handle_pipeline_selection_changed(self, selected, deselected):
        if not self.pipeline_view.selectionModel().hasSelection():
            self.params_group.setEnabled(False)
            return

        selected_index = self.pipeline_view.selectionModel().currentIndex().row()
        if self._pipeline and selected_index < len(self._pipeline.steps):
            step = self._pipeline.steps[selected_index]
            self._populate_parameter_ui(step)
            self.params_group.setEnabled(True)

    def _populate_parameter_ui(self, step: PreprocessingStep):
        # Clear existing parameter widgets
        for widget in self._parameter_widgets.values():
            widget.deleteLater()
        self._parameter_widgets.clear()
        
        # Find the method info from the registry
        method_info = None
        for category in self.METHOD_REGISTRY.values():
            if step.name in category:
                method_info = category[step.name]
                break
        
        if not method_info:
            return

        # Dynamically create widgets based on parameter definitions
        for p_name, p_config in method_info["params"].items():
            current_val = step.params.get(p_name)
            widget = ParameterSpinBoxSlider(
                label=p_name.replace("_", " ").title(),
                min_val=p_config[0],
                max_val=p_config[1],
                initial_val=current_val,
                # Odd-only step for window_length
                step=p_config[2] if len(p_config) > 2 else 0.1 
            )
            # Use a lambda to pass the step ID and parameter name
            widget.valueChanged.connect(
                lambda val, sid=step.step_id, pn=p_name: self._handle_param_changed(sid, pn, val)
            )
            self.params_layout.addRow(widget)
            self._parameter_widgets[p_name] = widget

    def _handle_param_changed(self, step_id: str, param_name: str, value: float):
        if not self._pipeline:
            return
        
        # For odd-only int parameters like 'window_length'
        if param_name == 'window_length':
            value = int(value)
            if value % 2 == 0: value += 1

        self._pipeline.update_step_params(step_id, {param_name: value})
        self._run_pipeline()

    def _run_pipeline(self):
        if not self._pipeline:
            return

        try:
            processed_spectrum = self._pipeline.apply()
            self.plot_widget.update_processed_spectrum(processed_spectrum)
        except Exception as e:
            self.status_message_requested.emit(f"Processing Error: {e}", 5000)
