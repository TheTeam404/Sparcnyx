import logging
import os
from logging.handlers import RotatingFileHandler
from typing import Optional

try:
    # Attempt to import configuration settings from config.py
    # This might fail if config.py is not yet fully defined or has issues,
    # so we provide sensible fallbacks.
    from config import (
        LOG_DIR, DEFAULT_LOG_FILE, MAX_LOG_FILE_SIZE_MB, MAX_LOG_FILE_COUNT, LOG_LEVEL
    )
    from utils.file_utils import ensure_directory_exists
except ImportError:
    # Fallback values if config or file_utils are not yet available/valid
    _DEFAULT_LOG_DIR = os.path.join(os.path.abspath(os.path.dirname(os.path.dirname(__file__))), 'logs')
    _DEFAULT_LOG_FILE_PATH = os.path.join(_DEFAULT_LOG_DIR, 'sparcnyx_fallback.log')
    _DEFAULT_MAX_LOG_SIZE_MB = 5  # Smaller fallback size
    _DEFAULT_MAX_LOG_COUNT = 3   # Fewer fallback files
    _DEFAULT_LOG_LEVEL = logging.INFO

    # Set up basic fallback logging immediately
    if not os.path.exists(_DEFAULT_LOG_DIR):
        os.makedirs(_DEFAULT_LOG_DIR, exist_ok=True) # Ensure fallback log dir exists

    logging.basicConfig(
        level=_DEFAULT_LOG_LEVEL,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            RotatingFileHandler(
                _DEFAULT_LOG_FILE_PATH,
                maxBytes=_DEFAULT_MAX_LOG_SIZE_MB * 1024 * 1024,
                backupCount=_DEFAULT_MAX_LOG_COUNT,
                encoding='utf-8'
            ),
            logging.StreamHandler() # Also log to console for visibility
        ]
    )
    logging.getLogger(__name__).warning("Failed to load full config. Using fallback logging settings. "
                                        "Please ensure config.py and utils.file_utils are correctly set up.")
    # Assign fallback values to variables for consistent usage below
    LOG_DIR = _DEFAULT_LOG_DIR
    DEFAULT_LOG_FILE = _DEFAULT_LOG_FILE_PATH
    MAX_LOG_FILE_SIZE_MB = _DEFAULT_MAX_LOG_SIZE_MB
    MAX_LOG_FILE_COUNT = _DEFAULT_MAX_LOG_COUNT
    LOG_LEVEL = _DEFAULT_LOG_LEVEL
    ensure_directory_exists = lambda path: os.makedirs(path, exist_ok=True) # Mock function if not imported


_loggers: dict[str, logging.Logger] = {} # Cache for already created loggers

def configure_logging(log_level: Optional[int] = None) -> None:
    """
    Configures the root logger for the Sparcnyx application.

    This function sets up file logging with rotation and console logging.
    It should be called once at the application's startup. If `log_level`
    is not provided, it defaults to the `LOG_LEVEL` defined in `config.py`.

    Args:
        log_level (Optional[int]): The logging level to set for the root logger.
                                   E.g., logging.INFO, logging.DEBUG.
    """
    # Ensure the log directory exists before proceeding
    if not ensure_directory_exists(LOG_DIR):
        # Fallback to current working directory if LOG_DIR creation fails critically
        fallback_log_dir = os.getcwd()
        logging.warning(f"Could not create log directory at {LOG_DIR}. Falling back to {fallback_log_dir}.")
        log_file_path = os.path.join(fallback_log_dir, os.path.basename(DEFAULT_LOG_FILE))
    else:
        log_file_path = DEFAULT_LOG_FILE

    # Get the root logger
    root_logger = logging.getLogger()
    if root_logger.handlers:
        # If handlers already exist (e.g., from fallback setup or prior calls),
        # clear them to prevent duplicate log entries.
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
            handler.close() # Important to close file handles

    root_logger.setLevel(log_level if log_level is not None else LOG_LEVEL)

    # Define a consistent formatter for all handlers
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 1. File Handler with Rotation
    file_handler = RotatingFileHandler(
        log_file_path,
        maxBytes=MAX_LOG_FILE_SIZE_MB * 1024 * 1024, # Convert MB to Bytes
        backupCount=MAX_LOG_FILE_COUNT,
        encoding='utf-8'
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # 2. Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    root_logger.info(f"Logging initialized. Level: {logging.getLevelName(root_logger.level)}. "
                     f"Log file: {log_file_path}")


def get_logger(name: str) -> logging.Logger:
    """
    Retrieves a named logger, ensuring it's properly configured.

    This function should be used by all modules to get their specific logger
    (e.g., `logger = get_logger(__name__)`). It ensures that loggers are
    cached and only configured once.

    Args:
        name (str): The name of the logger (typically `__name__` of the module).

    Returns:
        logging.Logger: The configured logger instance.
    """
    if name not in _loggers:
        # If root logger is not configured yet, configure it once.
        # This handles cases where a module tries to get a logger before
        # configure_logging is explicitly called at app startup.
        if not logging.getLogger().handlers:
            configure_logging()
            logging.getLogger(__name__).warning("Root logger configured implicitly by get_logger. "
                                                "Consider calling configure_logging() explicitly at app startup.")

        _loggers[name] = logging.getLogger(name)
        # By default, child loggers pass messages to their parent.
        # Since root logger is configured, child loggers don't need
        # separate handlers unless specific customization is required.
        # We ensure they inherit the level from the root.
        _loggers[name].setLevel(logging.getLogger().level) # Inherit level from root
    return _loggers[name]

# Ensure logging is configured as early as possible if this module is imported.
# This might implicitly configure it with default settings if 'configure_logging()'
# is not called explicitly by the main application.
# It's generally better to explicitly call configure_logging() in main.py,
# but this adds robustness.
if not logging.getLogger().handlers:
    try:
        configure_logging()
    except Exception as e:
        # Fallback to basic logging if even configure_logging() fails
        logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        logging.getLogger(__name__).exception("Critical error during initial logging configuration.")

# Example Usage (for demonstration, remove or protect in final production)
if __name__ == '__main__':
    # Ensure a clean slate for testing
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        handler.close()
    _loggers.clear()

    print("--- Testing Sparcnyx Logger ---")

    # Explicitly configure logging with DEBUG level for testing
    configure_logging(logging.DEBUG)

    # Get a logger for the current module
    app_logger = get_logger(__name__)
    app_logger.debug("This is a debug message from the main script.")
    app_logger.info("This is an info message from the main script after explicit config.")
    app_logger.warning("A warning has occurred here.")
    app_logger.error("An error message for a problem.")
    try:
        _ = 1 / 0
    except ZeroDivisionError:
        app_logger.exception("An exception occurred during a division by zero attempt.")

    # Get another logger for a 'submodule'
    sub_logger = get_logger("sparcnyx.submodule")
    sub_logger.info("This is an info message from a simulated submodule.")
    sub_logger.debug("This debug message from submodule should also appear as root is DEBUG.")

    # Test implicit configuration (if configure_logging() wasn't called)
    # To properly test this, you'd need to run this block in a fresh Python interpreter
    # without prior logging setup. For this __main__ block, we simulate it.
    print("\n--- Testing implicit configuration (simulated) ---")
    # Clear handlers again to simulate a fresh start
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        handler.close()
    _loggers.clear()

    # Getting a logger should now trigger implicit config
    implicit_logger = get_logger("sparcnyx.another_module")
    implicit_logger.info("This message should trigger implicit logging configuration.")
    implicit_logger.warning("Another message from implicitly configured logger.")

    print("\nLog messages should be printed to console and saved in the 'logs/' directory.")
    print(f"Check the log file: {DEFAULT_LOG_FILE}")
