# sparcnyx/gui/dialogs/about_dialog.py

"""
Defines the custom 'About' dialog for the Sparcnyx application.

This module contains `AboutDialog`, a simple QDialog that presents information
about the application, including its version, description, authors, and a link
to the organization's website.
"""

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QDialogButtonBox, QHBoxLayout, QFrame
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap

# Assuming project structure for imports
from config import (
    APP_NAME, APP_VERSION, APP_DESCRIPTION, APP_AUTHOR, APP_ORG_NAME,
    APP_ORG_DOMAIN, ICONS_DIR
)


class AboutDialog(QDialog):
    """
    A custom dialog to display information about the application.
    """
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle(f"About {APP_NAME}")
        self.setMinimumWidth(450)

        # --- Main Layout ---
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(15)

        # --- Top Section with Icon and Title ---
        top_layout = QHBoxLayout()
        top_layout.setSpacing(20)

        # Application Icon
        icon_label = QLabel()
        pixmap = QPixmap(f"{ICONS_DIR}/app-icon.svg")
        icon_label.setPixmap(pixmap.scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        
        # Title and Version
        title_layout = QVBoxLayout()
        title_layout.setSpacing(0)
        
        title_label = QLabel(f"<b>{APP_NAME}</b>")
        title_label.setStyleSheet("font-size: 24px;")
        
        version_label = QLabel(f"Version {APP_VERSION}")
        version_label.setStyleSheet("color: #a0a0a0; font-size: 14px;")
        
        title_layout.addWidget(title_label)
        title_layout.addWidget(version_label)
        title_layout.addStretch()

        top_layout.addWidget(icon_label)
        top_layout.addLayout(title_layout)

        # --- Information Section ---
        # Using a single QLabel with rich text for easy formatting
        info_text = f"""
        <p>{APP_DESCRIPTION}</p>
        <p><b>Authors:</b> {APP_AUTHOR}</p>
        <hr>
        <p>Copyright &copy; 2025 {APP_ORG_NAME}. All rights reserved.</p>
        <p>Visit us at: <a href="http://{APP_ORG_DOMAIN}">{APP_ORG_DOMAIN}</a></p>
        """
        
        info_label = QLabel(info_text)
        info_label.setWordWrap(True)
        # This is crucial to make the hyperlink clickable
        info_label.setOpenExternalLinks(True)
        info_label.setTextFormat(Qt.RichText)

        # --- OK Button ---
        button_box = QDialogButtonBox(QDialogButtonBox.Ok)
        button_box.accepted.connect(self.accept)

        # --- Assembly ---
        main_layout.addLayout(top_layout)
        main_layout.addWidget(info_label)
        main_layout.addWidget(button_box)
