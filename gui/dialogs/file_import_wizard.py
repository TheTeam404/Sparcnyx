# sparcnyx/gui/dialogs/file_import_wizard.py

"""
A multi-step wizard for robustly importing 1D spectral data from text files.

This module defines `FileImportWizard`, a QWizard that guides the user through
the process of parsing delimited text files (like CSV or TXT). It provides a
live preview and options for delimiters, header rows, and column assignments.
"""

import pandas as pd
import numpy as np
from PyQt5.QtWidgets import (
    QWizard, QWizardPage, QVBoxLayout, QGroupBox, QFormLayout, QComboBox,
    QSpinBox, QTableView, QHeaderView, QRadioButton, QHBoxLayout, QLabel
)
from PyQt5.QtGui import QStandardItemModel, QStandardItem

class FileImportWizard(QWizard):
    """
    A wizard that guides the user to import a 1D spectrum from a text file.
    """
    def __init__(self, file_path: str, parent=None):
        super().__init__(parent)
        self.file_path = file_path
        self.setWindowTitle("1D Spectrum Import Wizard")

        # Create and add the pages
        self.parsing_page = ParsingOptionsPage(self.file_path, self)
        self.column_page = ColumnAssignmentPage(self)
        
        self.addPage(self.parsing_page)
        self.addPage(self.column_page)
        
        # Share data between pages
        self.currentChanged.connect(self._on_page_changed)

    def _on_page_changed(self, page_id: int):
        """When moving to the column assignment page, pass the parsed DataFrame."""
        if self.page(page_id) == self.column_page:
            df = self.parsing_page.get_preview_dataframe()
            self.column_page.set_data_preview(df)

    def get_parsed_data(self) -> np.ndarray | None:
        """
        To be called after the wizard is accepted. Retrieves the final
        2-column numpy array (wavelength, intensity).

        Returns:
            A Nx2 NumPy array, or None if parsing was unsuccessful.
        """
        if self.result() == QWizard.Accepted:
            df = self.parsing_page.get_preview_dataframe()
            wl_col = self.column_page.get_wavelength_column()
            int_col = self.column_page.get_intensity_column()
            
            if df is not None and wl_col is not None and int_col is not None:
                # Select the two columns and convert to a numeric numpy array
                return df[[wl_col, int_col]].apply(pd.to_numeric, errors='coerce').dropna().to_numpy()
        return None


class ParsingOptionsPage(QWizardPage):
    """Page for setting delimiter and header options with a live preview."""
    def __init__(self, file_path: str, parent=None):
        super().__init__(parent)
        self.file_path = file_path
        self._df_preview: pd.DataFrame | None = None
        
        self.setTitle("Step 1: Parsing Options")
        self.setSubTitle("Select the file delimiter and number of header rows to skip.")

        layout = QVBoxLayout(self)
        options_group = QGroupBox("Options")
        options_layout = QFormLayout(options_group)

        # Delimiter selection
        self.delimiter_combo = QComboBox()
        self.delimiter_combo.addItems(["Comma (,)", "Tab", "Whitespace", "Semicolon (;)"])
        
        # Header rows
        self.header_spinbox = QSpinBox()
        self.header_spinbox.setRange(0, 50)
        self.header_spinbox.setToolTip("Number of lines to skip at the top of the file.")

        options_layout.addRow("Delimiter:", self.delimiter_combo)
        options_layout.addRow("Header Rows to Skip:", self.header_spinbox)
        
        # Data Preview
        preview_group = QGroupBox("Data Preview")
        preview_layout = QVBoxLayout(preview_group)
        self.preview_table = QTableView()
        self.preview_table.setAlternatingRowColors(True)
        self.preview_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.preview_model = QStandardItemModel()
        self.preview_table.setModel(self.preview_model)
        preview_layout.addWidget(self.preview_table)
        
        layout.addWidget(options_group)
        layout.addWidget(preview_group)
        
        # Connect signals to update preview
        self.delimiter_combo.currentTextChanged.connect(self.update_preview)
        self.header_spinbox.valueChanged.connect(self.update_preview)
        
        self._intelligent_guess()
        self.update_preview()

    def _intelligent_guess(self):
        """Tries to guess the delimiter and header from the file content."""
        with open(self.file_path, 'r') as f:
            lines = [f.readline() for _ in range(5)]
        
        # Simple guess logic
        if any(',' in line for line in lines): self.delimiter_combo.setCurrentText("Comma (,)")
        elif any('\t' in line for line in lines): self.delimiter_combo.setCurrentText("Tab")
        elif any(';' in line for line in lines): self.delimiter_combo.setCurrentText("Semicolon (;)")
        else: self.delimiter_combo.setCurrentText("Whitespace")

    def update_preview(self):
        delimiters = {
            "Comma (,)": ",", "Tab": "\t", "Whitespace": r'\s+', "Semicolon (;)": ";"
        }
        delimiter = delimiters[self.delimiter_combo.currentText()]
        header_rows = self.header_spinbox.value()
        
        try:
            self._df_preview = pd.read_csv(
                self.file_path,
                sep=delimiter,
                header=None, # We handle headers manually
                skiprows=header_rows,
                nrows=50, # Only read a small chunk for preview
                engine='python' # More robust for various delimiters
            )
            # Update QTableView
            self.preview_model.clear()
            self.preview_model.setHorizontalHeaderLabels([f"Col {i}" for i in range(self._df_preview.shape[1])])
            for i, row in self._df_preview.iterrows():
                items = [QStandardItem(str(val)) for val in row]
                self.preview_model.appendRow(items)

        except Exception as e:
            self.preview_model.clear()
            self.preview_model.setHorizontalHeaderLabels(["Error"])
            self.preview_model.appendRow([QStandardItem(f"Parsing failed: {e}")])
            self._df_preview = None

        self.completeChanged.emit()

    def isComplete(self) -> bool:
        return self._df_preview is not None and self._df_preview.shape[1] >= 2

    def get_preview_dataframe(self) -> pd.DataFrame | None:
        return self._df_preview

class ColumnAssignmentPage(QWizardPage):
    """Page for assigning which columns correspond to Wavelength and Intensity."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTitle("Step 2: Column Assignment")
        self.setSubTitle("Assign the 'Wavelength' and 'Intensity' columns from your data.")
        
        self.wl_col = None
        self.int_col = None
        self.num_cols = 0
        
        layout = QHBoxLayout(self)
        self.wl_group = QGroupBox("Wavelength Column")
        self.int_group = QGroupBox("Intensity Column")
        self.wl_layout = QVBoxLayout(self.wl_group)
        self.int_layout = QVBoxLayout(self.int_group)
        
        layout.addWidget(self.wl_group)
        layout.addWidget(self.int_group)
    
    def set_data_preview(self, df: pd.DataFrame | None):
        if df is None: return
        self.num_cols = df.shape[1]
        
        # Clear previous radio buttons
        for i in reversed(range(self.wl_layout.count())): self.wl_layout.itemAt(i).widget().deleteLater()
        for i in reversed(range(self.int_layout.count())): self.int_layout.itemAt(i).widget().deleteLater()
        
        # Create new radio buttons for each column
        for i in range(self.num_cols):
            wl_rb = QRadioButton(f"Column {i}")
            wl_rb.toggled.connect(lambda checked, col=i: self._set_wl_col(col) if checked else None)
            self.wl_layout.addWidget(wl_rb)

            int_rb = QRadioButton(f"Column {i}")
            int_rb.toggled.connect(lambda checked, col=i: self._set_int_col(col) if checked else None)
            self.int_layout.addWidget(int_rb)
        
        # Default assignment
        if self.num_cols >= 2:
            self.wl_layout.itemAt(0).widget().setChecked(True)
            self.int_layout.itemAt(1).widget().setChecked(True)
    
    def _set_wl_col(self, col_idx):
        self.wl_col = col_idx
        self.completeChanged.emit()
        
    def _set_int_col(self, col_idx):
        self.int_col = col_idx
        self.completeChanged.emit()
    
    def get_wavelength_column(self) -> int | None: return self.wl_col
    def get_intensity_column(self) -> int | None: return self.int_col
    
    def isComplete(self) -> bool:
        # Must select two different columns
        return self.wl_col is not None and self.int_col is not None and self.wl_col != self.int_col