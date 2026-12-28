# sparcnyx/gui/tabs/database_tab.py

"""
Defines the UI and logic for the Database Management tab.

This module contains `DatabaseTab`, a widget that provides an interface for
interacting with spectral line databases. It includes two primary functionalities:
1. Querying the online NIST LIBS database via the integrated API client.
2. Managing local, user-created custom databases (e.g., from CSV files).
"""

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QTableView, QLineEdit,
    QPushButton, QSplitter, QHeaderView, QFormLayout, QMessageBox, QTabWidget
)
from PyQt5.QtCore import pyqtSignal, Qt, QRunnable, QThreadPool, QObject, pyqtSlot
from PyQt5.QtGui import QStandardItemModel, QStandardItem

# Assuming project structure for imports
from core.api_integrations.nist_client import NISTLIBSClient
from core.errors import SparcnyxAPIError


# --- Worker for NIST API Queries ---
class NistQuerySignals(QObject):
    """Defines signals for the NIST query worker."""
    finished = pyqtSignal(list) # Emits the list of matching lines
    error = pyqtSignal(str)

class NistQueryWorker(QRunnable):
    """Worker thread for querying the NIST LIBS database API."""
    def __init__(self, element: str, min_wl: float, max_wl: float):
        super().__init__()
        self.signals = NistQuerySignals()
        self.element = element
        self.min_wl = min_wl
        self.max_wl = max_wl
        self.client = NISTLIBSClient()

    @pyqtSlot()
    def run(self):
        try:
            results = self.client.query_nist_libs(
                element_name=self.element,
                min_wavelength=self.min_wl,
                max_wavelength=self.max_wl
            )
            self.signals.finished.emit(results)
        except SparcnyxAPIError as e:
            self.signals.error.emit(e.message)
        except Exception as e:
            self.signals.error.emit(f"An unexpected error occurred: {e}")


class DatabaseTab(QWidget):
    """
    The widget for the "Database Management" tab.
    """
    status_message_requested = pyqtSignal(str, int)
    
    def __init__(self, parent: QWidget = None):
        super().__init__(parent)
        self.threadpool = QThreadPool()
        
        # --- Main Layout ---
        main_layout = QVBoxLayout(self)
        
        # --- Tab Widget for NIST vs. Custom ---
        self.tab_widget = QTabWidget()
        
        self.nist_tab = self._create_nist_tab()
        self.custom_db_tab = self._create_custom_db_tab()
        
        self.tab_widget.addTab(self.nist_tab, "NIST LIBS Database")
        self.tab_widget.addTab(self.custom_db_tab, "Custom Databases")
        
        main_layout.addWidget(self.tab_widget)
        self._connect_signals()

    def _create_nist_tab(self) -> QWidget:
        """Creates the UI for the NIST Database query tab."""
        widget = QWidget()
        main_splitter = QSplitter(Qt.Horizontal, widget)
        
        # Left Panel: Query Controls
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        query_group = QGroupBox("Query Parameters")
        query_layout = QFormLayout(query_group)
        
        self.element_input = QLineEdit("Fe") # Default to a common element
        self.min_wl_input = QLineEdit("200")
        self.max_wl_input = QLineEdit("900")
        self.query_nist_button = QPushButton("Query NIST Database")
        
        query_layout.addRow("Element Symbol:", self.element_input)
        query_layout.addRow("Min Wavelength (nm):", self.min_wl_input)
        query_layout.addRow("Max Wavelength (nm):", self.max_wl_input)
        query_layout.addRow(self.query_nist_button)
        
        control_layout.addWidget(query_group)
        control_layout.addStretch()
        
        # Right Panel: Results
        results_group = QGroupBox("Query Results")
        results_layout = QVBoxLayout(results_group)
        self.nist_results_table = QTableView()
        self.nist_results_table.setSortingEnabled(True)
        self.nist_results_model = QStandardItemModel()
        results_layout.addWidget(self.nist_results_table)
        
        main_splitter.addWidget(control_panel)
        main_splitter.addWidget(results_group)
        main_splitter.setSizes([300, 700])
        
        # Final layout for the widget
        final_layout = QHBoxLayout(widget)
        final_layout.addWidget(main_splitter)
        
        return widget

    def _create_custom_db_tab(self) -> QWidget:
        """Creates the UI for managing custom databases."""
        widget = QWidget()
        main_splitter = QSplitter(Qt.Horizontal, widget)
        
        # Left Panel: DB Management
        control_panel = QWidget()
        control_layout = QVBoxLayout(control_panel)
        manage_group = QGroupBox("Manage Databases")
        manage_layout = QVBoxLayout(manage_group)
        
        self.import_csv_button = QPushButton("Import from CSV...")
        self.new_db_button = QPushButton("Create New Database")
        self.delete_db_button = QPushButton("Delete Selected")
        
        manage_layout.addWidget(self.import_csv_button)
        manage_layout.addWidget(self.new_db_button)
        manage_layout.addWidget(self.delete_db_button)
        manage_layout.addStretch()
        
        control_layout.addWidget(manage_group)
        control_layout.addStretch()
        
        # Right Panel: DB Contents
        contents_group = QGroupBox("Database Contents")
        contents_layout = QVBoxLayout(contents_group)
        self.custom_db_table = QTableView()
        self.custom_db_model = QStandardItemModel()
        contents_layout.addWidget(self.custom_db_table)
        
        main_splitter.addWidget(control_panel)
        main_splitter.addWidget(contents_group)
        main_splitter.setSizes([300, 700])

        final_layout = QHBoxLayout(widget)
        final_layout.addWidget(main_splitter)
        
        return widget

    def _connect_signals(self):
        self.query_nist_button.clicked.connect(self._run_nist_query)
        # TODO: Connect buttons for custom DB management
        # self.import_csv_button.clicked.connect(...)
        
    def _run_nist_query(self):
        """Validates input and starts the background worker for a NIST query."""
        try:
            element = self.element_input.text().strip()
            min_wl = float(self.min_wl_input.text())
            max_wl = float(self.max_wl_input.text())
            if not element:
                raise ValueError("Element symbol cannot be empty.")
            if min_wl >= max_wl:
                raise ValueError("Min wavelength must be less than max wavelength.")
        except ValueError as e:
            QMessageBox.warning(self, "Invalid Input", str(e))
            return

        self.status_message_requested.emit(f"Querying NIST for {element} lines...", 0) # 0 for persistent
        self.query_nist_button.setEnabled(False)
        
        worker = NistQueryWorker(element, min_wl, max_wl)
        worker.signals.finished.connect(self._on_nist_query_finished)
        worker.signals.error.connect(self._on_nist_query_error)
        self.threadpool.start(worker)

    def _on_nist_query_finished(self, results: list):
        """Handles the successful completion of a NIST query."""
        self.status_message_requested.emit(f"Found {len(results)} lines for '{self.element_input.text()}'.", 5000)
        self.query_nist_button.setEnabled(True)
        self._populate_nist_table(results)

    def _on_nist_query_error(self, error_message: str):
        """Handles errors returned from the NIST query worker."""
        self.status_message_requested.emit("NIST query failed.", 5000)
        self.query_nist_button.setEnabled(True)
        QMessageBox.critical(self, "NIST Query Error", error_message)

    def _populate_nist_table(self, lines: list):
        """Fills the NIST results table with data."""
        self.nist_results_model.clear()
        headers = ["Wavelength (nm)", "Element", "Ionization", "Rel. Int.", "Source"]
        self.nist_results_model.setHorizontalHeaderLabels(headers)
        
        for line in lines:
            wl_item = QStandardItem(f"{line.get('wavelength', 0):.4f}")
            el_item = QStandardItem(str(line.get('element', '')))
            ion_item = QStandardItem(str(line.get('ionization_state', '')))
            int_item = QStandardItem(str(line.get('relative_intensity', '')))
            src_item = QStandardItem("NIST API")
            
            # Set items to be non-editable
            for item in [wl_item, el_item, ion_item, int_item, src_item]:
                item.setEditable(False)
            
            self.nist_results_model.appendRow([wl_item, el_item, ion_item, int_item, src_item])
            
        self.nist_results_table.setModel(self.nist_results_model)
        self.nist_results_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)