# sparcnyx/gui/tabs/chemometrics_tab.py

"""
Defines the UI and logic for the Chemometrics tab.

This module contains `ChemometricsTab`, a widget that serves as the central
hub for all multivariate analysis methods like PCA, PLS-DA, LDA, SVM, and ANN.
It allows users to select a method, configure its parameters, manage class
labels, and visualize the results.
"""
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QTableView, QComboBox,
    QPushButton, QSplitter, QHeaderView, QFormLayout, QMessageBox
)
from PyQt5.QtCore import pyqtSignal, Qt, QRunnable, QThreadPool, QObject, pyqtSlot
from PyQt5.QtGui import QStandardItemModel, QStandardItem

# Assuming project structure for imports
from sparcnyx.analysis.chemometrics import (
    pca_analysis, plsda_analysis, lda_analysis, svm_analysis, ann_analysis
)
from sparcnyx.gui.widgets.spectrum_plot_widget import SpectrumPlotWidget
from sparcnyx.gui.widgets.progress_dialog import ProgressDialog
from sparcnyx.gui.widgets.parameter_spinbox_slider import ParameterSpinBoxSlider


# --- Worker for Chemometrics ---
class ChemometricsSignals(QObject):
    """Defines signals for the chemometrics worker."""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

class ChemometricsWorker(QRunnable):
    """Generic worker thread for running any chemometrics function."""
    def __init__(self, func, **kwargs):
        super().__init__()
        self.signals = ChemometricsSignals()
        self.func = func
        self.kwargs = kwargs

    @pyqtSlot()
    def run(self):
        try:
            results = self.func(**self.kwargs)
            self.signals.finished.emit(results)
        except Exception as e:
            self.signals.error.emit(str(e))


class ChemometricsTab(QWidget):
    """
    The widget for the "Chemometrics" tab.
    """
    # Define signals as needed
    
    def __init__(self, parent: QWidget = None):
        super().__init__(parent)
        
        self._dataset: np.ndarray | None = None
        self._sample_names: list[str] = []
        self._current_results: dict | None = None
        self._parameter_widgets = {}
        self.threadpool = QThreadPool()

        # --- Method Registry for Dynamic UI ---
        self.METHOD_REGISTRY = {
            "PCA": {"func": pca_analysis.perform_pca, "params": {"n_components": (1, 10)}},
            "PLS-DA": {"func": plsda_analysis.perform_plsda, "params": {"n_components": (1, 10)}},
            "LDA": {"func": lda_analysis.perform_lda, "params": {"n_components": (1, 10)}},
            "SVM": {"func": svm_analysis.perform_svm, "params": {"C": (0.1, 10.0), "gamma": ["scale", "auto"]}},
            "ANN": {"func": ann_analysis.perform_ann, "params": {"alpha": (0.0001, 0.1), "max_iter": (100, 1000)}}
        }

        # --- Layouts ---
        main_splitter = QSplitter(Qt.Horizontal, self)
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        
        # --- Left Panel: Controls ---
        # 1. Method Selection
        method_group = QGroupBox("1. Analysis Method")
        method_layout = QFormLayout(method_group)
        self.method_combo = QComboBox()
        self.method_combo.addItems(self.METHOD_REGISTRY.keys())
        method_layout.addRow("Select Method:", self.method_combo)

        # 2. Method Parameters
        self.params_group = QGroupBox("2. Method Parameters")
        self.params_layout = QFormLayout(self.params_group)
        
        # 3. Data & Labels
        labels_group = QGroupBox("3. Data and Class Labels")
        labels_layout = QVBoxLayout(labels_group)
        self.labels_table = QTableView()
        self.labels_model = QStandardItemModel()
        self.labels_table.setModel(self.labels_model)
        labels_layout.addWidget(self.labels_table)

        # 4. Action Button
        self.run_button = QPushButton("Run Analysis")
        self.run_button.setMinimumHeight(40)

        control_layout.addWidget(method_group)
        control_layout.addWidget(self.params_group)
        control_layout.addWidget(labels_group)
        control_layout.addWidget(self.run_button)
        control_layout.addStretch()

        # --- Right Panel: Results ---
        results_splitter = QSplitter(Qt.Vertical, self)
        
        plot1_group = QGroupBox("Plot 1")
        plot1_layout = QVBoxLayout(plot1_group)
        self.plot1_widget = SpectrumPlotWidget()
        plot1_layout.addWidget(self.plot1_widget)
        
        plot2_group = QGroupBox("Plot 2")
        plot2_layout = QVBoxLayout(plot2_group)
        self.plot2_widget = SpectrumPlotWidget()
        plot2_layout.addWidget(self.plot2_widget)

        # --- Assembly ---
        results_splitter.addWidget(plot1_group)
        results_splitter.addWidget(plot2_group)

        main_splitter.addWidget(control_panel)
        main_splitter.addWidget(results_splitter)
        main_splitter.setSizes([450, 800])

        top_level_layout = QVBoxLayout(self)
        top_level_layout.addWidget(main_splitter)
        
        self._connect_signals()
        self._populate_parameter_ui() # Initial population

    def _connect_signals(self):
        self.method_combo.currentTextChanged.connect(self._populate_parameter_ui)
        self.run_button.clicked.connect(self._run_analysis)

    def set_dataset(self, dataset: np.ndarray, sample_names: list[str]):
        """Public method to update the tab with a new dataset for analysis."""
        self._dataset = dataset
        self._sample_names = sample_names
        self._populate_labels_table()

    def _populate_labels_table(self):
        self.labels_model.clear()
        self.labels_model.setHorizontalHeaderLabels(["Sample Name", "Class Label"])
        for name in self._sample_names:
            name_item = QStandardItem(name)
            name_item.setEditable(False)
            # Default class label is '1'
            class_item = QStandardItem("1")
            self.labels_model.appendRow([name_item, class_item])
        self.labels_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

    def _populate_parameter_ui(self):
        # Clear existing widgets
        while self.params_layout.count():
            self.params_layout.takeAt(0).widget().deleteLater()
        self._parameter_widgets = {}

        method = self.method_combo.currentText()
        if method not in self.METHOD_REGISTRY: return

        # Default scaling option for all methods
        scaler_combo = QComboBox()
        scaler_combo.addItems(["Auto-scale", "Mean Center", "None"])
        self.params_layout.addRow("Data Scaling:", scaler_combo)
        self._parameter_widgets['scaling'] = scaler_combo
        
        params = self.METHOD_REGISTRY[method]["params"]
        for p_name, p_config in params.items():
            if isinstance(p_config, tuple): # Assumes SpinBox/Slider
                widget = ParameterSpinBoxSlider(p_name.replace("_", " ").title(),
                                                p_config[0], p_config[1], p_config[0], 
                                                step=1 if isinstance(p_config[0], int) else 0.01)
            elif isinstance(p_config, list): # Assumes ComboBox
                widget = QComboBox()
                widget.addItems([str(item) for item in p_config])
            self.params_layout.addRow(f"{p_name.title()}:", widget)
            self._parameter_widgets[p_name] = widget

    def _run_analysis(self):
        if self._dataset is None:
            QMessageBox.warning(self, "No Data", "Please load a dataset with multiple spectra first.")
            return

        method_name = self.method_combo.currentText()
        method_info = self.METHOD_REGISTRY[method_name]
        
        # Gather parameters from UI
        kwargs = {}
        for p_name, widget in self._parameter_widgets.items():
            if isinstance(widget, ParameterSpinBoxSlider):
                kwargs[p_name] = widget.value()
            elif isinstance(widget, QComboBox):
                kwargs[p_name] = widget.currentText()
        
        # Handle labels for supervised methods
        is_supervised = "labels" in method_info["func"].__code__.co_varnames
        if is_supervised:
            labels = [self.labels_model.item(row, 1).text() for row in range(self.labels_model.rowCount())]
            kwargs["labels"] = labels

        kwargs["data"] = self._dataset

        self.progress_dialog = ProgressDialog(f"Running {method_name}", "Training model...", self)
        worker = ChemometricsWorker(method_info["func"], **kwargs)
        worker.signals.finished.connect(self._on_analysis_finished)
        worker.signals.error.connect(lambda e: QMessageBox.critical(self, "Analysis Error", e))
        
        self.threadpool.start(worker)
        self.progress_dialog.exec_()
        
    def _on_analysis_finished(self, results):
        self.progress_dialog.force_close()
        self._current_results = results
        QMessageBox.information(self, "Success", f"{self.method_combo.currentText()} analysis complete.")
        self._update_plots()

    def _update_plots(self):
        if not self._current_results: return
        
        self.plot1_widget.clear_plot()
        self.plot2_widget.clear_plot()
        
        method = self.method_combo.currentText()

        # Custom plotting logic for each method
        if method == "PCA":
            scores = self._current_results['scores']
            loadings = self._current_results['loadings']
            explained_var = self._current_results['explained_variance_ratio']
            
            # Plot 1: Scores Plot
            self.plot1_widget.axes.scatter(scores[:, 0], scores[:, 1])
            self.plot1_widget.set_title("Scores Plot")
            self.plot1_widget.set_labels(f"PC1 ({explained_var[0]:.1%})", f"PC2 ({explained_var[1]:.1%})")
            
            # Plot 2: Loadings Plot
            self.plot2_widget.axes.plot(loadings[0, :], label="PC1")
            self.plot2_widget.axes.plot(loadings[1, :], label="PC2")
            self.plot2_widget.set_title("Loadings Plot")
            self.plot2_widget.set_labels("Variable Index", "Loading Value")
            self.plot2_widget.axes.legend()

        # TODO: Add plotting logic for PLS-DA, LDA, etc.
        
        self.plot1_widget.canvas.draw_idle()
        self.plot2_widget.canvas.draw_idle()