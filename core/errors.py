import logging
from typing import Optional , Any

# Setup a basic logger for this module if it's run independently,
# otherwise, the main application logger will be configured.
# This ensures that even if custom_exceptions are raised before the main logger
# is fully initialized, there's still a fallback logging mechanism.
try:
    from core.logger import get_logger
    logger = get_logger(__name__)
except ImportError:
    logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    logger.warning("core.logger not yet available. Using basic logging for core.errors.")


class SparcnyxError(Exception):
    """
    Base class for all custom exceptions in Sparcnyx.

    Provides a standardized structure for application-specific errors,
    allowing for consistent error handling and logging throughout the software.
    All custom exceptions should inherit from this class.
    """
    def __init__(self, message: str = "An unknown Sparcnyx error occurred.",
                 details: Optional[str] = None, error_code: Optional[int] = None,
                 log_level: int = logging.ERROR):
        """
        Initializes a SparcnyxError.

        Args:
            message (str): A concise, user-friendly message describing the error.
            details (Optional[str]): More verbose, technical details for debugging.
                                     This might include stack traces or specific conditions.
            error_code (Optional[int]): A unique numerical identifier for the error,
                                        useful for internationalization or programmatic handling.
            log_level (int): The logging level at which this error should be recorded.
                             Defaults to logging.ERROR.
        """
        super().__init__(message)
        self.message = message
        self.details = details
        self.error_code = error_code
        self.log_level = log_level
        self._log_error()

    def _log_error(self) -> None:
        """
        Internal method to log the exception when it is instantiated.
        Ensures consistent logging of all Sparcnyx-specific errors.
        """
        log_msg = f"SparcnyxError [{self.error_code or 'N/A'}]: {self.message}"
        if self.details:
            log_msg += f" Details: {self.details}"

        # Using logger.log to dynamically set the level based on self.log_level
        logger.log(self.log_level, log_msg, exc_info=(self.log_level >= logging.ERROR))


class SparcnyxConfigurationError(SparcnyxError):
    """
    Raised when there's an issue with application configuration,
    such as missing settings, invalid paths, or incorrect API keys.
    """
    def __init__(self, message: str = "Application configuration is invalid or incomplete.",
                 details: Optional[str] = None, error_code: int = 1001,
                 log_level: int = logging.CRITICAL):
        super().__init__(message, details, error_code, log_level)


class SparcnyxFileError(SparcnyxError):
    """
    Base class for all file-related exceptions (I/O, permissions, format).
    """
    def __init__(self, message: str = "A file system operation failed.",
                 filepath: Optional[str] = None, details: Optional[str] = None,
                 error_code: int = 2000, log_level: int = logging.ERROR):
        if filepath:
            message += f" File: '{filepath}'"
        super().__init__(message, details, error_code, log_level)
        self.filepath = filepath


class SparcnyxFileNotFoundError(SparcnyxFileError):
    """
    Raised when a required file does not exist.
    """
    def __init__(self, message: str = "File not found.",
                 filepath: Optional[str] = None, details: Optional[str] = None,
                 error_code: int = 2001, log_level: int = logging.ERROR):
        super().__init__(message, filepath, details, error_code, log_level)


class SparcnyxFilePermissionsError(SparcnyxFileError):
    """
    Raised when there are insufficient permissions for a file operation.
    """
    def __init__(self, message: str = "Insufficient permissions for file operation.",
                 filepath: Optional[str] = None, details: Optional[str] = None,
                 error_code: int = 2002, log_level: int = logging.ERROR):
        super().__init__(message, filepath, details, error_code, log_level)


class SparcnyxInvalidFileFormatError(SparcnyxFileError):
    """
    Raised when a file's content or structure does not match the expected format.
    """
    def __init__(self, message: str = "The file format is invalid.",
                 filepath: Optional[str] = None, expected_format: Optional[str] = None,
                 details: Optional[str] = None, error_code: int = 2003,
                 log_level: int = logging.ERROR):
        if expected_format:
            message += f" Expected: {expected_format}"
        super().__init__(message, filepath, details, error_code, log_level)
        self.expected_format = expected_format


class SparcnyxDataError(SparcnyxError):
    """
    Base class for all exceptions related to data processing, validation, or integrity.
    """
    def __init__(self, message: str = "Data processing encountered an issue.",
                 details: Optional[str] = None, error_code: int = 3000,
                 log_level: int = logging.ERROR):
        super().__init__(message, details, error_code, log_level)


class SparcnyxInvalidDataError(SparcnyxDataError):
    """
    Raised when input data is malformed, outside expected ranges, or otherwise unsuitable.
    """
    def __init__(self, message: str = "Input data is invalid or malformed.",
                 parameter: Optional[str] = None, value: Optional[Any] = None,
                 expected_range: Optional[str] = None, details: Optional[str] = None,
                 error_code: int = 3001, log_level: int = logging.ERROR):
        if parameter:
            message += f" Parameter: '{parameter}'"
        if value is not None:
            message += f" Value: '{value}'"
        if expected_range:
            message += f" Expected: {expected_range}"
        super().__init__(message, details, error_code, log_level)
        self.parameter = parameter
        self.value = value
        self.expected_range = expected_range


class SparcnyxProcessingError(SparcnyxDataError):
    """
    Raised when a data processing step (e.g., preprocessing, peak finding) fails.
    """
    def __init__(self, message: str = "Data processing step failed.",
                 step_name: Optional[str] = None, details: Optional[str] = None,
                 error_code: int = 3002, log_level: int = logging.ERROR):
        if step_name:
            message += f" Step: '{step_name}'"
        super().__init__(message, details, error_code, log_level)
        self.step_name = step_name


class SparcnyxFitError(SparcnyxDataError):
    """
    Raised when a peak fitting or chemometric model fitting process fails to converge or
    produces invalid results.
    """
    def __init__(self, message: str = "Fitting algorithm failed to converge or produced invalid results.",
                 model_name: Optional[str] = None, details: Optional[str] = None,
                 error_code: int = 3003, log_level: int = logging.ERROR):
        if model_name:
            message += f" Model: '{model_name}'"
        super().__init__(message, details, error_code, log_level)
        self.model_name = model_name


class SparcnyxDatabaseError(SparcnyxError):
    """
    Raised when there's an issue with database operations (NIST cache, custom DBs).
    """
    def __init__(self, message: str = "Database operation failed.",
                 db_name: Optional[str] = None, details: Optional[str] = None,
                 error_code: int = 4000, log_level: int = logging.ERROR):
        if db_name:
            message += f" Database: '{db_name}'"
        super().__init__(message, details, error_code, log_level)
        self.db_name = db_name


class SparcnyxAPIError(SparcnyxError):
    """
    Raised when there's an issue with external API calls (e.g., NIST LIBS API).
    """
    def __init__(self, message: str = "External API call failed.",
                 api_endpoint: Optional[str] = None, http_status: Optional[int] = None,
                 details: Optional[str] = None, error_code: int = 4001,
                 log_level: int = logging.ERROR):
        if api_endpoint:
            message += f" API: '{api_endpoint}'"
        if http_status:
            message += f" HTTP Status: {http_status}"
        super().__init__(message, details, error_code, log_level)
        self.api_endpoint = api_endpoint
        self.http_status = http_status


class SparcnyxUIError(SparcnyxError):
    """
    Raised when a critical UI component fails or an invalid UI state is encountered.
    """
    def __init__(self, message: str = "User interface component error.",
                 component_name: Optional[str] = None, details: Optional[str] = None,
                 error_code: int = 5000, log_level: int = logging.ERROR):
        if component_name:
            message += f" Component: '{component_name}'"
        super().__init__(message, details, error_code, log_level)
        self.component_name = component_name


class SparcnyxWorkerThreadError(SparcnyxError):
    """
    Raised when an error occurs within a background worker thread.
    """
    def __init__(self, message: str = "Background worker thread encountered an error.",
                 thread_name: Optional[str] = None, original_exception: Optional[Exception] = None,
                 details: Optional[str] = None, error_code: int = 6000,
                 log_level: int = logging.ERROR):
        if thread_name:
            message += f" Thread: '{thread_name}'"
        if original_exception:
            if details:
                details += f"\nOriginal Exception: {type(original_exception).__name__}: {original_exception}"
            else:
                details = f"Original Exception: {type(original_exception).__name__}: {original_exception}"
        super().__init__(message, details, error_code, log_level)
        self.thread_name = thread_name
        self.original_exception = original_exception

# Example Usage (for demonstration, remove in final production)
if __name__ == '__main__':
    print("--- Testing Sparcnyx Custom Exceptions ---")

    try:
        # SparcnyxError base class
        raise SparcnyxError("This is a generic Sparcnyx error.", details="Something really went wrong here.", error_code=9999, log_level=logging.WARNING)
    except SparcnyxError as e:
        print(f"Caught: {e.message} (Code: {e.error_code})")

    try:
        # SparcnyxConfigurationError
        raise SparcnyxConfigurationError("API key for NIST is missing.", details="Ensure NIST_LIBS_API_KEY is set in config.py.")
    except SparcnyxConfigurationError as e:
        print(f"Caught: {e.message} (Code: {e.error_code})")

    try:
        # SparcnyxFileNotFoundError
        raise SparcnyxFileNotFoundError(filepath="/nonexistent/path/data.csv", details="User attempted to load a non-existent spectrum file.")
    except SparcnyxFileNotFoundError as e:
        print(f"Caught: {e.message} (Code: {e.error_code})")

    try:
        # SparcnyxInvalidFileFormatError
        raise SparcnyxInvalidFileFormatError(filepath="/data/spectrum.txt", expected_format="HDF5 (.h5)", details="Attempted to load a .txt file as HDF5 mapping data.")
    except SparcnyxInvalidFileFormatError as e:
        print(f"Caught: {e.message} (Code: {e.error_code})")

    try:
        # SparcnyxInvalidDataError
        raise SparcnyxInvalidDataError("Invalid baseline correction parameter.", parameter="lambda", value=-10.0, expected_range="> 0")
    except SparcnyxInvalidDataError as e:
        print(f"Caught: {e.message} (Code: {e.error_code})")

    try:
        # SparcnyxProcessingError
        raise SparcnyxProcessingError("Spectrum smoothing failed due to insufficient data points.", step_name="Savitzky-Golay")
    except SparcnyxProcessingError as e:
        print(f"Caught: {e.message} (Code: {e.error_code})")

    try:
        # SparcnyxFitError
        raise SparcnyxFitError("Gaussian fit did not converge after max iterations.", model_name="Gaussian", details="Levenberg-Marquardt algorithm stuck.")
    except SparcnyxFitError as e:
        print(f"Caught: {e.message} (Code: {e.error_code})")

    try:
        # SparcnyxAPIError
        raise SparcnyxAPIError("NIST API returned a 404.", api_endpoint="https://physics.nist.gov/asd", http_status=404, details="The requested element was not found on the NIST server.")
    except SparcnyxAPIError as e:
        print(f"Caught: {e.message} (Code: {e.error_code})")

    try:
        # SparcnyxWorkerThreadError with an original exception
        try:
            # Deliberately cause a ZeroDivisionError for demonstration
            _ = 1 / 0
        except ZeroDivisionError as original_exc:
            raise SparcnyxWorkerThreadError("Analysis thread terminated unexpectedly.", thread_name="AutoFitWorker", original_exception=original_exc)
    except SparcnyxWorkerThreadError as e:
        print(f"Caught: {e.message} (Code: {e.error_code})")
        print(f"Details: {e.details}")

    print("\nCheck the console output for logged messages as well.")