# sparcnyx/gui/widgets/progress_dialog.py

"""
A robust, non-blocking, and thread-safe progress indicator dialog.

This module defines `ProgressDialog`, a custom wrapper around Qt's
`QProgressDialog` that is specifically designed to display progress for
computationally intensive tasks running in a background thread without
blocking the main GUI event loop.
"""

from PyQt5.QtWidgets import QProgressDialog, QApplication
from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot

class ProgressDialog(QProgressDialog):
    """
    A modal progress dialog that is updated via signals from a worker thread.
    """

    # Signal to request cancellation from the main thread to the worker.
    cancelled = pyqtSignal()

    def __init__(self,
                 title: str = "Processing...",
                 label_text: str = "Please wait...",
                 parent=None):
        """
        Initializes the ProgressDialog.

        Args:
            title: The text to display in the dialog's title bar.
            label_text: The initial text to display above the progress bar.
            parent: The parent widget. The dialog will be centered on it.
        """
        super().__init__(label_text, "Cancel", 0, 100, parent)
        
        # --- Configuration for Robust Behavior ---

        # Set the window title.
        self.setWindowTitle(title)
        
        # Make the dialog modal, blocking interaction with the parent window
        # but NOT the GUI thread's event loop.
        self.setWindowModality(Qt.WindowModality.WindowModal)
        
        # The dialog will automatically show itself once the minimum duration
        # has passed and progress has been set. This prevents flickering for
        # very short tasks. A value of 0 means it will show immediately.
        self.setMinimumDuration(500) # ms

        # The dialog will automatically close itself when the value reaches the maximum.
        self.setAutoClose(True)
        
        # The dialog will automatically reset itself (hide) if the value is reset to 0.
        self.setAutoReset(True)

        # Connect the dialog's built-in cancel button signal to our custom
        # `cancelled` signal. This allows the worker to connect to it.
        super().canceled.connect(self.cancelled.emit)
    
    @pyqtSlot(int, int, str)
    def update_progress(self, current_step: int, total_steps: int, message: str):
        """
        A thread-safe slot to update the progress dialog's state.

        This is the primary method that should be connected to a signal from a
        background worker thread.

        Args:
            current_step: The current progress step (e.g., 5).
            total_steps: The total number of steps for the task (e.g., 100).
            message: The message to display for the current step.
        """
        # Ensure total_steps is not zero to prevent division errors
        if total_steps <= 0:
            return

        # Calculate the percentage value for the progress bar
        percentage = int((current_step / total_steps) * 100)
        
        # Update the dialog's properties. These calls are thread-safe.
        self.setLabelText(f"{message}\n({current_step} / {total_steps})")
        self.setValue(percentage)
        
        # Process events to ensure the GUI updates immediately and the cancel
        # button remains responsive. QProgressDialog often handles this well,
        # but an explicit call guarantees it.
        QApplication.processEvents()

    @pyqtSlot()
    def force_close(self):
        """
        A slot to forcefully close the dialog, for example, when the worker
        finishes early or encounters an error.
        """
        # Setting the value to maximum will trigger auto-close.
        self.setValue(self.maximum())
        self.close()

    def wasCanceled(self) -> bool:
        """
        Overrides the base method for clarity and consistency. Checks if the
        user has clicked the cancel button.

        This method should be periodically checked by the background worker
        to allow for graceful termination of the task.

        Returns:
            True if the cancel button was clicked, False otherwise.
        """
        return super().wasCanceled()

