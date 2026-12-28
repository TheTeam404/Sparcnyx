# sparcnyx/gui/main_window.py

"""
Defines the main window of the Sparcnyx application.

This module contains the `MainWindow` class, which serves as the primary graphical
user interface container. It sets up the main window structure, including the menu
bar, status bar, and a central widget area that can switch between a welcome
screen and the main tabbed interface for project analysis.
"""

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QAction, QTabWidget, QVBoxLayout, QStackedWidget,
    QMessageBox
)
from PyQt5.QtCore import pyqtSignal, QSize
from PyQt5.QtGui import QIcon

# Assuming project structure for imports
from config import APP_NAME, APP_VERSION, APP_DESCRIPTION, ICONS_DIR
from gui.widgets.welcome_screen_widget import WelcomeScreenWidget
# We'll import the tab widgets once they are created
# from sparcnyx.gui.tabs.data_input_tab import DataInputTab
# ... and so on


class MainWindow(QMainWindow):
    """
    The main application window, containing all UI elements.
    """
    # Signal emitted when the main window is ready to be shown.
    ui_ready = pyqtSignal()
    # Signal emitted when the user attempts to close the window.
    # The application controller will handle saving unsaved changes.
    close_requested = pyqtSignal()

    def __init__(self):
        super().__init__()

        self.setWindowTitle(f"{APP_NAME} - v{APP_VERSION}")
        self.setWindowIcon(QIcon(f"{ICONS_DIR}/app-icon.svg"))
        self.setMinimumSize(1200, 800)
        self.resize(1600, 900)

        # --- Actions ---
        self._create_actions()

        # --- Menu Bar ---
        self._create_menu_bar()
        
        # --- Status Bar ---
        self.statusBar().showMessage("Welcome to Sparcnyx!")

        # --- Central Widget Management ---
        # A QStackedWidget allows us to easily switch between the welcome
        # screen and the main project tabs.
        self.central_stacked_widget = QStackedWidget()
        
        # 1. Welcome Screen
        self.welcome_screen = WelcomeScreenWidget()
        
        # 2. Main Project Interface (Tab Widget)
        self.project_tabs = QTabWidget()
        self.project_tabs.setTabsClosable(False) # For now, tabs are fixed
        self.project_tabs.setObjectName("mainTabWidget")
        
        # --- Add placeholder tabs for now ---
        # These will be replaced by the actual tab widgets later.
        # self.data_input_tab = DataInputTab()
        # self.project_tabs.addTab(self.data_input_tab, "1. Data Input")
        # ... add other tabs ...

        # Add the two main views to the stacked widget
        self.central_stacked_widget.addWidget(self.welcome_screen)
        self.central_stacked_widget.addWidget(self.project_tabs)
        
        self.setCentralWidget(self.central_stacked_widget)
        
        # Start by showing the welcome screen
        self.show_welcome_screen()

        # Emit the signal that the UI is constructed and ready.
        self.ui_ready.emit()

    def _create_actions(self):
        """Creates all QAction objects for menus and toolbars."""
        self.new_project_action = QAction(QIcon(f"{ICONS_DIR}/new-file.svg"), "&New Project", self)
        self.open_project_action = QAction(QIcon(f"{ICONS_DIR}/open-folder.svg"), "&Open Project...", self)
        self.save_project_action = QAction(QIcon(f"{ICONS_DIR}/save.svg"), "&Save Project", self)
        self.save_project_as_action = QAction("&Save Project As...", self)
        self.exit_action = QAction("E&xit", self)
        
        self.about_action = QAction("&About Sparcnyx", self)
        
        # Initially, project-specific actions are disabled
        self.save_project_action.setEnabled(False)
        self.save_project_as_action.setEnabled(False)

    def _create_menu_bar(self):
        """Creates the main window's menu bar."""
        menu_bar = self.menuBar()
        
        # File Menu
        file_menu = menu_bar.addMenu("&File")
        file_menu.addAction(self.new_project_action)
        file_menu.addAction(self.open_project_action)
        file_menu.addSeparator()
        file_menu.addAction(self.save_project_action)
        file_menu.addAction(self.save_project_as_action)
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)
        
        # Help Menu
        help_menu = menu_bar.addMenu("&Help")
        help_menu.addAction(self.about_action)

    # --- Public Methods for Controller Interaction ---

    def show_welcome_screen(self):
        """Switches the central view to the Welcome Screen."""
        self.central_stacked_widget.setCurrentWidget(self.welcome_screen)
        # Disable project actions when no project is open
        self.save_project_action.setEnabled(False)
        self.save_project_as_action.setEnabled(False)

    def show_project_tabs(self):
        """Switches the central view to the main project Tab Widget."""
        self.central_stacked_widget.setCurrentWidget(self.project_tabs)
        # Enable project actions now that a project is active
        self.save_project_action.setEnabled(True)
        self.save_project_as_action.setEnabled(True)

    def get_welcome_screen(self) -> WelcomeScreenWidget:
        """Provides direct access to the welcome screen instance."""
        return self.welcome_screen

    def update_window_title(self, project_name: str = ""):
        """Updates the window title to include the current project name."""
        if project_name:
            self.setWindowTitle(f"{project_name} - {APP_NAME}")
        else:
            self.setWindowTitle(f"{APP_NAME} - v{APP_VERSION}")

    def show_status_message(self, message: str, timeout: int = 5000):
        """Displays a message in the status bar for a specified duration."""
        self.statusBar().showMessage(message, timeout)
    
    def show_about_dialog(self):
        """Displays the 'About Sparcnyx' message box."""
        QMessageBox.about(
            self,
            "About Sparcnyx",
            f"<h2>{APP_NAME} v{APP_VERSION}</h2>"
            f"<p>{APP_DESCRIPTION}</p>"
            "<p>Built for advanced analysis of Laser-Induced Breakdown "
            "Spectroscopy (LIBS) data.</p>"
            "<p>Copyright &copy; 2025 Team404. All rights reserved.</p>"
        )

    # --- Event Handling ---
    def closeEvent(self, a0):
        """
        Overrides the default close event to emit a custom signal.
        This allows the main application controller to intercept the close
        request and perform actions like checking for unsaved changes before
        the application quits.
        """
        # Emit our custom signal
        self.close_requested.emit()
        # Ignore the default event; the controller will decide whether to
        # actually close the window after handling the signal.
        a0.ignore()