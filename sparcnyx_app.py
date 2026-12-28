# sparcnyx/sparcnyx_app.py

"""
The main application controller for Sparcnyx.

This module contains the `SparcnyxApplication` class, which serves as the
central controller in a Model-View-Controller (MVC) architecture. It is
responsible for:
- Initializing the QApplication and the MainWindow (the View).
- Managing the application's state, including the current project (the Model).
- Connecting UI signals (e.g., button clicks, menu actions) to backend logic.
- Handling core application workflows like creating, opening, saving, and
  closing projects.
"""

import os
import sys
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

# Assuming project structure for imports
from gui.main_window import MainWindow
from core.project_model import Project
from core.errors import SparcnyxError


class SparcnyxApplication:
    """
    The master controller that orchestrates the entire application.
    """
    def __init__(self, argv: list):
        self._app = QApplication(argv)
        self._main_window = MainWindow()
        self._current_project: Project | None = None

        self._connect_signals()

    def _connect_signals(self):
        """
        Connects all signals from the UI (View) to handler slots in this controller.
        """
        # --- Main Window Signals ---
        self._main_window.close_requested.connect(self._handle_close_request)
        
        # --- File Menu Actions ---
        self._main_window.new_project_action.triggered.connect(self._handle_new_project)
        self._main_window.open_project_action.triggered.connect(self._handle_open_project)
        self._main_window.save_project_action.triggered.connect(self._handle_save_project)
        self._main_window.exit_action.triggered.connect(lambda: self._main_window.close())
        
        # --- Help Menu Actions ---
        self._main_window.about_action.triggered.connect(self._main_window.show_about_dialog)

        # --- Welcome Screen Signals ---
        welcome_screen = self._main_window.get_welcome_screen()
        welcome_screen.new_project_requested.connect(self._handle_new_project)
        # Connect both overloaded signals for opening projects
        welcome_screen.open_project_requested[str].connect(self._handle_open_project)
        welcome_screen.open_project_requested.connect(self._handle_open_project)

    def run(self) -> int:
        """
        Starts the application.

        Returns:
            The exit code of the application.
        """
        self._main_window.show()
        return self._app.exec_()

    def _handle_new_project(self):
        """
        Handles the workflow for creating a new project.
        """
        if not self._prompt_save_unsaved_changes():
            return # User cancelled the operation

        # Use QFileDialog to get a directory and project name
        # The 'save' dialog is more intuitive for creating something new
        path = QFileDialog.getSaveFileName(
            self._main_window,
            "Create New Sparcnyx Project",
            "", # Start in default directory
            f"Sparcnyx Project (*{Project._PROJECT_FILE_EXTENSION})"
        )[0]

        if not path:
            return # User cancelled the dialog

        try:
            # A project is a folder, named after what the user typed.
            folder = path.removesuffix(Project._PROJECT_FILE_EXTENSION)
            self._current_project = Project(os.path.basename(folder), folder)
            self._main_window.update_window_title(self._current_project.name)
            self._main_window.show_project_tabs()
            self._main_window.show_status_message(f"Project '{self._current_project.name}' created.", 5000)
        except SparcnyxError as e:
            QMessageBox.critical(self._main_window, "Error Creating Project", str(e))
            self._current_project = None

    def _handle_open_project(self, path: str | None = None):
        """
        Handles the workflow for opening an existing project.

        Args:
            path: An optional file path (e.g., from a recent projects link).
                  If None, a file dialog will be shown.
        """
        if not self._prompt_save_unsaved_changes():
            return

        if not path:
            path = QFileDialog.getExistingDirectory(
                self._main_window,
                "Open Sparcnyx Project Directory",
                ""
            )
        
        if not path:
            return

        try:
            self._current_project = Project.load(path)
            self._main_window.update_window_title(self._current_project.name)
            self._main_window.show_project_tabs()
            self._main_window.show_status_message(f"Project '{self._current_project.name}' loaded.", 5000)
        except SparcnyxError as e:
            QMessageBox.critical(self._main_window, "Error Opening Project", str(e))
            self._current_project = None
    
    def _handle_save_project(self):
        """
        Handles saving the currently active project.
        """
        if not self._current_project:
            return
        
        try:
            self._current_project.save()
            self._main_window.show_status_message(f"Project '{self._current_project.name}' saved successfully.", 3000)
        except SparcnyxError as e:
            QMessageBox.critical(self._main_window, "Error Saving Project", str(e))

    def _prompt_save_unsaved_changes(self) -> bool:
        """
        Checks if the current project has unsaved changes and prompts the user.

        Returns:
            False if the user cancels the parent operation, True otherwise.
        """
        if self._current_project and getattr(self._current_project, "is_modified", lambda: False)():
            msg_box = QMessageBox(self._main_window)
            msg_box.setIcon(QMessageBox.Warning)
            msg_box.setText(f"The project '{self._current_project.name}' has been modified.")
            msg_box.setInformativeText("Do you want to save your changes?")
            msg_box.setStandardButtons(QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            msg_box.setDefaultButton(QMessageBox.Save)
            
            ret = msg_box.exec_()
            
            if ret == QMessageBox.Save:
                self._handle_save_project()
                return True
            elif ret == QMessageBox.Discard:
                return True
            elif ret == QMessageBox.Cancel:
                return False # Abort the operation that triggered this prompt
        
        return True # No unsaved changes, or no project open

    def _handle_close_request(self):
        """
        Handles the main window's close request signal.
        """
        if self._prompt_save_unsaved_changes():
            # If the operation was not cancelled, it's safe to quit.
            self._app.quit()