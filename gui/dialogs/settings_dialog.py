# sparcnyx/gui/dialogs/settings_dialog.py

"""
Defines the application's settings and preferences dialog.

This module contains `SettingsDialog`, a QDialog that provides a user interface
for viewing and modifying various application settings, such as theme, default
parameters, and plot colors.
"""

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QTabWidget, QWidget, QFormLayout, QComboBox,
    QDialogButtonBox, QGroupBox, QLabel
)
from PyQt5.QtCore import pyqtSignal

# Assuming project structure for imports
from config import DEFAULT_THEME, APP_NAME

class SettingsDialog(QDialog):
    """
    A dialog for configuring application-wide settings.
    """
    # Signal emitted when a setting that requires a live update is changed.
    # Payload is the theme name (e.g., 'dark', 'light').
    theme_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.setWindowTitle(f"{APP_NAME} Settings")
        self.setMinimumWidth(500)
        
        # --- Main Layout ---
        main_layout = QVBoxLayout(self)
        
        # --- Tab Widget for Organization ---
        self.tab_widget = QTabWidget()
        
        # Create and add the different settings pages
        self.appearance_tab = self._create_appearance_tab()
        self.general_tab = self._create_general_tab() # Placeholder for future settings
        
        self.tab_widget.addTab(self.appearance_tab, "Appearance")
        self.tab_widget.addTab(self.general_tab, "General")
        
        main_layout.addWidget(self.tab_widget)
        
        # --- OK and Cancel Buttons ---
        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        main_layout.addWidget(button_box)

        # --- Load Initial Settings ---
        self._load_settings()

    def _create_appearance_tab(self) -> QWidget:
        """Creates the widget for the 'Appearance' settings tab."""
        tab_widget = QWidget()
        layout = QVBoxLayout(tab_widget)
        
        theme_group = QGroupBox("Theme")
        theme_layout = QFormLayout(theme_group)
        
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["dark", "light"])
        
        # Connect the signal for live preview
        self.theme_combo.currentTextChanged.connect(self.theme_changed.emit)
        
        theme_layout.addRow("Application Theme:", self.theme_combo)
        
        layout.addWidget(theme_group)
        layout.addStretch()
        
        return tab_widget

    def _create_general_tab(self) -> QWidget:
        """Creates a placeholder widget for 'General' settings."""
        tab_widget = QWidget()
        layout = QVBoxLayout(tab_widget)
        
        # Placeholder for future settings like default project directory, etc.
        placeholder_label = QLabel("General application settings will be configured here.")
        layout.addWidget(placeholder_label)
        layout.addStretch()
        
        return tab_widget

    def _load_settings(self):
        """
        Loads the current settings into the UI widgets.
        (In a full app, this would read from a QSettings object or config file).
        """
        # For now, we just load the compile-time default from config.py
        self.theme_combo.setCurrentText(DEFAULT_THEME)

    def get_settings(self) -> dict:
        """
        Retrieves the configured settings from the UI widgets.
        This is called by the main controller after the dialog is accepted.

        Returns:
            A dictionary of the settings.
        """
        settings = {
            "theme": self.theme_combo.currentText()
        }
        return settings

    def accept(self):
        """
        Overrides the default accept behavior.
        (Here you would save the settings to a persistent file).
        """
        # In a full implementation:
        # settings = self.get_settings()
        # save_settings_to_file(settings)
        print("Settings saved (simulation).")
        super().accept()

    def reject(self):
        """
        Overrides the default reject behavior.
        This ensures that any live-previewed changes are reverted.
        """
        # Revert any live changes by emitting the original setting
        self.theme_changed.emit(DEFAULT_THEME) # Reverts theme to original
        super().reject()