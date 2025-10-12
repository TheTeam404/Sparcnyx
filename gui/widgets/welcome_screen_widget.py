# sparcnyx/gui/widgets/welcome_screen_widget.py

"""
The Welcome Screen widget for the Sparcnyx application.

This module defines `WelcomeScreenWidget`, the initial view presented to the
user upon application startup. It provides clear, primary actions for creating
a new project or opening an existing one, and includes a section for quickly
accessing recent projects.
"""

from PyQt5.QtWidgets import (
    QWidget, QPushButton, QLabel, QVBoxLayout, QHBoxLayout, QFrame, QSizePolicy
)
from PyQt5.QtCore import Qt, pyqtSignal, QSize
from PyQt5.QtGui import QFont, QIcon
from typing import Optional, List, Tuple

# Assuming project structure for imports
from config import APP_NAME, APP_DESCRIPTION, ICONS_DIR


class WelcomeScreenWidget(QWidget):
    """
    A widget that serves as the application's landing page.
    """
    # Signal emitted when the user clicks the "New Project" button.
    new_project_requested = pyqtSignal()
    # Signal emitted when the user wants to open a project.
    # It carries an optional string payload for the file path, which is
    # used when a user clicks on a recent project link.
    open_project_requested = pyqtSignal([str], []) # Overloaded signal
    def __init__(self, parent: Optional[QWidget] = None):
        """
        Initializes the WelcomeScreenWidget.
        """
        super().__init__(parent)
        super().__init__(parent)

        # --- Styling and Configuration ---
        self.setStyleSheet(self._get_stylesheet())
        self.setObjectName("welcomeScreen")

        # --- Main Layout ---
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(50, 50, 50, 50)
        main_layout.addStretch() # Center the content horizontally

        content_layout = QVBoxLayout()
        content_layout.setSpacing(15)
        content_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # --- Title and Subtitle ---
        title_font = QFont("Segoe UI", 36, QFont.Bold)
        title_label = QLabel(APP_NAME)
        title_label.setFont(title_font)
        title_label.setObjectName("titleLabel")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        subtitle_label = QLabel(APP_DESCRIPTION)
        subtitle_label.setObjectName("subtitleLabel")
        subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # --- Primary Action Buttons ---
        button_layout = QHBoxLayout()
        button_layout.setSpacing(20)

        self.new_project_button = QPushButton(" New Project")
        self.new_project_button.setIcon(QIcon(f"{ICONS_DIR}/new-file.svg"))
        self.new_project_button.setIconSize(QSize(32, 32))
        self.new_project_button.setObjectName("actionButton")
        self.new_project_button.setFixedSize(200, 60)

        self.open_project_button = QPushButton(" Open Project...")
        self.open_project_button.setIcon(QIcon(f"{ICONS_DIR}/open-folder.svg"))
        self.open_project_button.setIconSize(QSize(32, 32))
        self.open_project_button.setObjectName("actionButton")
        self.open_project_button.setFixedSize(200, 60)

        button_layout.addWidget(self.new_project_button)
        button_layout.addWidget(self.open_project_button)

        # --- Recent Projects Section ---
        self.recent_projects_layout = QVBoxLayout()
        self.recent_projects_layout.setSpacing(5)
        
        recent_title = QLabel("Recent Projects")
        recent_title.setObjectName("recentTitleLabel")

        # --- Assembly ---
        content_layout.addWidget(title_label)
        content_layout.addWidget(subtitle_label)
        content_layout.addSpacing(40)
        content_layout.addLayout(button_layout)
        content_layout.addSpacing(40)
        
        # Add a separator line
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        separator.setFrameShadow(QFrame.Sunken)
        separator.setObjectName("separator")
        content_layout.addWidget(separator)

        content_layout.addSpacing(20)
        content_layout.addWidget(recent_title)
        content_layout.addLayout(self.recent_projects_layout)
        content_layout.addStretch() # Push content to the top

        main_layout.addLayout(content_layout)
        main_layout.addStretch() # Center the content horizontally

        # --- Signal Connections ---
        self.new_project_button.clicked.connect(self.new_project_requested.emit)
        # Connect the parameter-less version of the overloaded signal
        self.open_project_button.clicked.connect(self.open_project_requested.emit)

    def populate_recent_projects(self, projects: List[Tuple[str, str]]):
        """
        Clears and repopulates the list of recent projects.

        Args:
            projects: A list of tuples, where each tuple is (project_name, project_path).
        """
        # --- Clear existing project links ---
        # A robust way to clear a layout of all its widgets
        while self.recent_projects_layout.count():
            child = self.recent_projects_layout.takeAt(0)
            widget = child.widget() if child is not None else None
            if widget is not None:
                widget.deleteLater()

        # --- Populate with new links ---
        if not projects:
            no_recent_label = QLabel("No recent projects found.")
            no_recent_label.setObjectName("noRecentLabel")
            self.recent_projects_layout.addWidget(no_recent_label)
        else:
            for name, path in projects:
                link_button = QPushButton(name)
                link_button.setObjectName("recentLinkButton")
                link_button.setToolTip(path)
                # Use a lambda to pass the specific path when this button is clicked
                link_button.clicked.connect(
                    lambda checked=False, p=path: self.open_project_requested[str].emit(p)
                )
                self.recent_projects_layout.addWidget(link_button)

    def _get_stylesheet(self) -> str:
        """Returns the QSS stylesheet for the widget."""
        return """
            #welcomeScreen {
                background-color: #2e2e2e;
            }
            #titleLabel {
                color: #ffffff;
            }
            #subtitleLabel {
                color: #a0a0a0;
                font-size: 14px;
            }
            #actionButton {
                background-color: #007acc;
                color: white;
                border: none;
                padding: 10px;
                font-size: 16px;
                border-radius: 5px;
            }
            #actionButton:hover {
                background-color: #005c99;
            }
            #separator {
                background-color: #505050;
            }
            #recentTitleLabel {
                color: #c0c0c0;
                font-size: 16px;
                font-weight: bold;
                margin-bottom: 10px;
            }
            #recentLinkButton {
                background-color: transparent;
                color: #0099ff;
                border: none;
                text-align: left;
                padding: 4px;
                font-size: 14px;
            }
            #recentLinkButton:hover {
                text-decoration: underline;
                color: #66c2ff;
            }
            #noRecentLabel {
                color: #808080;
                font-style: italic;
            }
        """