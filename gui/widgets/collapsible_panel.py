# sparcnyx/gui/widgets/collapsible_panel.py

"""
A custom, animated, collapsible panel widget.

This module defines `CollapsiblePanel`, a reusable QWidget that can contain
any other widget and provides a button to smoothly expand or collapse its
content area. This is ideal for creating clean and organized user interfaces,
allowing users to show or hide detailed information or settings.
"""

from PyQt5.QtCore import (
    Qt, QPropertyAnimation, QParallelAnimationGroup, QEasingCurve, pyqtSlot
)
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QPushButton, QFrame, QScrollArea
)
from typing import Optional


class CollapsiblePanel(QWidget):
    """
    A widget that can be collapsed or expanded to show/hide its content.
    """
    def __init__(self, title: str = "", parent: Optional[QWidget] = None):
        """
        Initializes the CollapsiblePanel.

        Args:
            title: The text to be displayed on the toggle button.
            parent: The parent widget in the Qt hierarchy.
        """
        super().__init__(parent)
        super().__init__(parent)

        # --- Constants ---
        self.ANIMATION_DURATION = 300  # ms for a smooth animation

        # --- Widgets ---
        self.toggle_button = QPushButton(f"▶ {title}")
        self.toggle_button.setStyleSheet("""
            QPushButton {
                text-align: left;
                padding: 5px;
                border: none;
                font-weight: bold;
                background-color: #404040; /* A neutral dark color */
            }
            QPushButton:hover {
                background-color: #505050;
            }
        """)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(False) # Start collapsed

        # The content area will hold the user's widget
        self.content_area = QScrollArea()
        self.content_area.setFrameShape(QFrame.NoFrame)
        self.content_area.setWidgetResizable(True)
        # Initially, the content area is hidden
        self.content_area.setMaximumHeight(0)
        self.content_area.setMinimumHeight(0)
        
        # --- Animation Setup ---
        self.animation = QPropertyAnimation(self.content_area, b"maximumHeight")
        self.animation.setDuration(self.ANIMATION_DURATION)
        self.animation.setEasingCurve(QEasingCurve.InOutQuad) # A smooth ease-in/out curve

        # --- Layout ---
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(self.toggle_button)
        main_layout.addWidget(self.content_area)

        # --- Connections ---
        self.toggle_button.toggled.connect(self._on_toggled)

    def setTitle(self, title: str):
        """
        Updates the title text on the toggle button.
        The arrow indicator is preserved.
        """
        is_checked = self.toggle_button.isChecked()
        arrow = "▼" if is_checked else "▶"
        self.toggle_button.setText(f"{arrow} {title}")
        
    def setContent(self, content_widget: QWidget):
        """
        Sets the widget to be displayed within the collapsible content area.

        Args:
            content_widget: The widget to be shown or hidden.
        """
        # Place the content widget inside the scroll area
        self.content_area.setWidget(content_widget)

    @pyqtSlot(bool)
    def _on_toggled(self, checked: bool):
        """
        Handles the toggle button's checked state to trigger the animation.

        Args:
            checked: True if the panel should be expanded, False if collapsed.
        """
        content_widget = self.content_area.widget()
        if content_widget is None:
            # If there's no content, there's nothing to do.
            return

        # Update the arrow icon to reflect the new state
        arrow = "▼" if checked else "▶"
        current_title = " ".join(self.toggle_button.text().split(" ")[1:])
        self.toggle_button.setText(f"{arrow} {current_title}")

        # --- Robust Animation Logic ---
        # The animation will smoothly transition the maximumHeight property.
        
        # Calculate the height of the content. `sizeHint` provides the
        # recommended size for the widget.
        collapsed_height = 0
        expanded_height = content_widget.sizeHint().height()

        # Set the animation's start and end values based on the new state.
        self.animation.setStartValue(self.content_area.maximumHeight())
        if checked:
            self.animation.setEndValue(expanded_height)
        else:
            self.animation.setEndValue(collapsed_height)
        
        self.animation.start()