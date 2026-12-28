# sparcnyx/gui/tabs/data_input_tab.py

"""
Defines the UI and logic for the Data Input tab.

This module contains `DataInputTab`, a widget that allows users to load
1D spectral data (e.g., from CSV, TXT) and 2D mapping data (from HDF5 files)
into the current project. It also displays a list of all data currently
loaded in the project.
"""

import numpy as np
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QGroupBox, QTreeView,
    QFileDialog, QMessageBox, QAbstractItemView
)
from PyQt5.QtGui import QStandardItemModel, QStandardItem, QIcon
from PyQt5.QtCore import pyqtSignal, QSize

# Assuming project structure for imports
from config import ICONS_DIR
from core.spectrum_data import SpectrumData, MapData
from core.hdf5_parser import HDF5Parser
from core.project_model import Project
from core.errors import SparcnyxError
# from sparcnyx.gui.dialogs.file_import_wizard import FileImportWizard # To be created


class DataInputTab(QWidget):
    """
    The widget for the "Data Input" tab, handling data ingestion.
    """
    # Signal emitted when a new 1D spectrum has been successfully loaded.
    # Payload is the new SpectrumData object.
    spectrum_loaded = pyqtSignal(SpectrumData)
    
    # Signal emitted when a new 2D map has been successfully loaded.
    # Payload is the new MapData object.
    map_loaded = pyqtSignal(MapData)

    def __init__(self, parent: QWidget = None):
        super().__init__(parent)

        # --- Main Layout ---
        main_layout = QHBoxLayout(self)
        main_layout.setSpacing(15)

        # --- Left Side: Control Panel ---
        control_panel_layout = QVBoxLayout()
        control_panel_layout.setSpacing(10)

        # Import Actions GroupBox
        import_group = QGroupBox("Import Data")
        import_layout = QVBoxLayout()
        
        self.load_spectrum_button = QPushButton(" Load 1D Spectrum File(s)...")
        self.load_spectrum_button.setIcon(QIcon(f"{ICONS_DIR}/add-file.svg"))
        self.load_spectrum_button.setIconSize(QSize(24, 24))
        self.load_spectrum_button.setMinimumHeight(40)

        self.load_map_button = QPushButton(" Load 2D Map File (.h5)...")
        self.load_map_button.setIcon(QIcon(f"{ICONS_DIR}/add-map.svg"))
        self.load_map_button.setIconSize(QSize(24, 24))
        self.load_map_button.setMinimumHeight(40)

        import_layout.addWidget(self.load_spectrum_button)
        import_layout.addWidget(self.load_map_button)
        import_group.setLayout(import_layout)

        control_panel_layout.addWidget(import_group)
        control_panel_layout.addStretch()

        # --- Right Side: Data List View ---
        data_list_group = QGroupBox("Project Data")
        data_list_layout = QVBoxLayout()
        
        self.data_tree_view = QTreeView()
        self.data_tree_view.setEditTriggers(QAbstractItemView.NoEditTriggers) # Read-only
        self.data_tree_model = QStandardItemModel()
        self.data_tree_model.setHorizontalHeaderLabels(["Label", "Type", "UID"])
        self.data_tree_view.setModel(self.data_tree_model)
        self.data_tree_view.header().setStretchLastSection(False)
        self.data_tree_view.header().resizeSection(0, 250) # Label
        self.data_tree_view.header().resizeSection(1, 100) # Type

        data_list_layout.addWidget(self.data_tree_view)
        data_list_group.setLayout(data_list_layout)

        # --- Assembly ---
        main_layout.addLayout(control_panel_layout, 1) # 1/3 of the space
        main_layout.addWidget(data_list_group, 2)    # 2/3 of the space

        # --- Connections ---
        self.load_spectrum_button.clicked.connect(self._handle_load_spectrum)
        self.load_map_button.clicked.connect(self._handle_load_map)

    def _handle_load_spectrum(self):
        """
        Opens a file dialog to select 1D spectrum files and initiates the import wizard.
        """
        # For now, we'll implement a simple text loader. This will be replaced
        # by the FileImportWizard later.
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open 1D Spectrum File(s)",
            "",
            "Text Files (*.txt *.csv *.dat);;All Files (*)"
        )

        if not file_paths:
            return

        for path in file_paths:
            try:
                # Basic loader assuming two columns (wavelength, intensity)
                data = np.loadtxt(path)
                if data.ndim != 2 or data.shape[1] != 2:
                    raise SparcnyxError("Invalid file format. Expected two columns.")
                
                spectrum = SpectrumData(wavelength=data[:, 0], intensity=data[:, 1], original_filepath=path)
                self.spectrum_loaded.emit(spectrum)

            except Exception as e:
                QMessageBox.critical(self, "Import Error", f"Failed to load file '{path}':\n{e}")

    def _handle_load_map(self):
        """
        Opens a file dialog to select a 2D map file and triggers the HDF5 parser.
        """
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open 2D Map File",
            "",
            "HDF5 Files (*.h5 *.hdf5);;All Files (*)"
        )

        if not file_path:
            return
        
        try:
            # Use the robust backend parser we already built
            map_data = HDF5Parser.parse_h5_file(file_path)
            self.map_loaded.emit(map_data)
        except SparcnyxError as e:
            # Catch our custom, user-friendly errors from the backend
            QMessageBox.critical(
                self,
                "Map Load Error",
                f"Failed to load HDF5 map file:\n\n{e.message}\n\nDetails: {e.details}"
            )

    def update_data_list(self, project: Project):
        """
        Clears and repopulates the data list view from the current project state.
        This method is designed to be called by the main controller.
        """
        self.data_tree_model.clear()
        self.data_tree_model.setHorizontalHeaderLabels(["Label", "Type", "UID"])
        
        if not project:
            return

        # Create parent nodes for organization
        spectra_parent = QStandardItem("1D Spectra")
        spectra_parent.setIcon(QIcon(f"{ICONS_DIR}/spectrum.svg"))
        maps_parent = QStandardItem("2D Maps")
        maps_parent.setIcon(QIcon(f"{ICONS_DIR}/map.svg"))

        for uid, spectrum in project.spectra.items():
            label_item = QStandardItem(spectrum.label)
            type_item = QStandardItem("Spectrum")
            uid_item = QStandardItem(str(uid))
            spectra_parent.appendRow([label_item, type_item, uid_item])
        
        for uid, map_data in project.maps.items():
            label_item = QStandardItem(map_data.map_label)
            type_item = QStandardItem("Map")
            uid_item = QStandardItem(str(uid))
            maps_parent.appendRow([label_item, type_item, uid_item])

        root = self.data_tree_model.invisibleRootItem()
        if spectra_parent.rowCount() > 0:
            root.appendRow(spectra_parent)
        if maps_parent.rowCount() > 0:
            root.appendRow(maps_parent)
        
        self.data_tree_view.expandAll()