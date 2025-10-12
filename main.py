"""
The main entry point for the Sparcnyx application.

This script is responsible for initializing the QApplication, creating the main
application controller (`SparcnyxApplication`), and starting the event loop.
This is the file that should be executed to run the program.
"""

import sys

# We assume that the sparcnyx package is installed or that the project's
# root directory is in the Python path.
# Try importing from the local directory if the package import fails
try:
    from sparcnyx_app import SparcnyxApplication
except ModuleNotFoundError:
    from sparcnyx_app import SparcnyxApplication

def main() -> int:
    """
    The main function that launches the Sparcnyx application.

    Returns:
        The exit status code of the application.
    """
    try:
        # Create the master application controller, passing command-line arguments.
        # This allows Qt to parse its own arguments (e.g., for styling).
        app = SparcnyxApplication(sys.argv)
        
        # Start the application's event loop and return its exit code.
        return app.run()

    except Exception as e:
        # A top-level catch for any unhandled exceptions during initialization.
        # This is a last resort to prevent the application from crashing silently.
        # In a production build, this could log to a critical error file.
        print(f"CRITICAL ERROR: A fatal exception occurred during application startup: {e}", file=sys.stderr)
        # Return a non-zero exit code to indicate failure.
        return 1


if __name__ == "__main__":
    # This is the official entry point of the program.
    # We call the main function and ensure the application exits with the
    # appropriate status code.
    sys.exit(main())