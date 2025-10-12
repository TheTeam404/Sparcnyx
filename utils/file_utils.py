import os
import json
import logging
from typing import Union, List, Dict, Any, Optional

# Assume logger is configured in core/logger.py and can be imported
# For now, we'll use a basic logger that can be replaced later.
# In a real setup, we'd import from `sparcnyx.core.logger`.
logger = logging.getLogger(__name__)

# Fallback logger setup if `core.logger` isn't fully integrated yet
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logger.info("Using basic logger in file_utils.py. Replace with core.logger later.")


def get_absolute_path(relative_path: str, base_dir: Optional[str] = None) -> str:
    """
    Constructs an absolute path from a relative path, relative to the base directory.

    Args:
        relative_path (str): The path relative to the base directory.
        base_dir (Optional[str]): The base directory to resolve the relative path against.
                                   If None, uses the directory of this file as a fallback,
                                   but ideally should be provided (e.g., from config.BASE_DIR).

    Returns:
        str: The absolute path.
    """
    if base_dir is None:
        # Fallback: assume base_dir is two levels up from this file (sparcnyx/utils/file_utils.py)
        # In actual app, config.BASE_DIR should be passed.
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    return os.path.abspath(os.path.join(base_dir, relative_path))


def ensure_directory_exists(path: str) -> bool:
    """
    Ensures that a directory exists. If it doesn't, it creates it.

    Args:
        path (str): The path to the directory.

    Returns:
        bool: True if the directory exists or was created, False otherwise.
    """
    try:
        os.makedirs(path, exist_ok=True)
        logger.debug(f"Ensured directory exists: {path}")
        return True
    except OSError as e:
        logger.error(f"Failed to create directory '{path}': {e}", exc_info=True)
        return False


def is_valid_filepath(filepath: str) -> bool:
    """
    Checks if a given string is a valid and existing file path.

    Args:
        filepath (str): The path to check.

    Returns:
        bool: True if the path is a valid and existing file, False otherwise.
    """
    return os.path.isfile(filepath)


def is_valid_directory(dirpath: str) -> bool:
    """
    Checks if a given string is a valid and existing directory path.

    Args:
        dirpath (str): The path to check.

    Returns:
        bool: True if the path is a valid and existing directory, False otherwise.
    """
    return os.path.isdir(dirpath)


def get_filename_without_extension(filepath: str) -> str:
    """
    Extracts the filename from a path without its extension.

    Args:
        filepath (str): The full path to the file.

    Returns:
        str: The filename without extension.
    """
    return os.path.splitext(os.path.basename(filepath))[0]


def get_file_extension(filepath: str) -> str:
    """
    Extracts the file extension from a path.

    Args:
        filepath (str): The full path to the file.

    Returns:
        str: The file extension (e.g., ".csv", ".h5"), including the dot.
             Returns an empty string if no extension.
    """
    return os.path.splitext(filepath)[1]


def read_text_file(filepath: str, encoding: str = 'utf-8') -> Optional[List[str]]:
    """
    Reads a text file and returns its content as a list of lines.

    Args:
        filepath (str): The path to the text file.
        encoding (str): The encoding to use when reading the file.

    Returns:
        Optional[List[str]]: A list of lines, or None if an error occurred.
    """
    if not is_valid_filepath(filepath):
        logger.warning(f"Attempted to read non-existent file: {filepath}")
        return None
    try:
        with open(filepath, 'r', encoding=encoding) as f:
            lines = f.readlines()
        logger.debug(f"Successfully read text file: {filepath}")
        return lines
    except Exception as e:
        logger.error(f"Error reading text file '{filepath}': {e}", exc_info=True)
        return None


def write_text_file(filepath: str, content: Union[str, List[str]], encoding: str = 'utf-8') -> bool:
    """
    Writes content to a text file.

    Args:
        filepath (str): The path to the text file.
        content (Union[str, List[str]]): The string or list of strings to write.
        encoding (str): The encoding to use when writing the file.

    Returns:
        bool: True if writing was successful, False otherwise.
    """
    try:
        # Ensure parent directory exists before writing
        parent_dir = os.path.dirname(filepath)
        if parent_dir and not ensure_directory_exists(parent_dir):
            return False

        with open(filepath, 'w', encoding=encoding) as f:
            if isinstance(content, list):
                f.writelines(content)
            else:
                f.write(content)
        logger.info(f"Successfully wrote text file: {filepath}")
        return True
    except Exception as e:
        logger.error(f"Error writing text file '{filepath}': {e}", exc_info=True)
        return False


def read_json_file(filepath: str, encoding: str = 'utf-8') -> Optional[Dict[str, Any]]:
    """
    Reads a JSON file and returns its content as a dictionary.

    Args:
        filepath (str): The path to the JSON file.
        encoding (str): The encoding to use when reading the file.

    Returns:
        Optional[Dict[str, Any]]: The content of the JSON file, or None if an error occurred.
    """
    if not is_valid_filepath(filepath):
        logger.warning(f"Attempted to read non-existent JSON file: {filepath}")
        return None
    try:
        with open(filepath, 'r', encoding=encoding) as f:
            data = json.load(f)
        logger.debug(f"Successfully read JSON file: {filepath}")
        return data
    except json.JSONDecodeError as e:
        logger.error(f"JSON decoding error in '{filepath}': {e}", exc_info=True)
        return None
    except Exception as e:
        logger.error(f"Error reading JSON file '{filepath}': {e}", exc_info=True)
        return None


def write_json_file(filepath: str, data: Dict[str, Any], indent: int = 4, encoding: str = 'utf-8') -> bool:
    """
    Writes a dictionary to a JSON file.

    Args:
        filepath (str): The path to the JSON file.
        data (Dict[str, Any]): The dictionary to write.
        indent (int): Number of spaces to use for indentation in the JSON file.
        encoding (str): The encoding to use when writing the file.

    Returns:
        bool: True if writing was successful, False otherwise.
    """
    try:
        # Ensure parent directory exists before writing
        parent_dir = os.path.dirname(filepath)
        if parent_dir and not ensure_directory_exists(parent_dir):
            return False

        with open(filepath, 'w', encoding=encoding) as f:
            json.dump(data, f, indent=indent)
        logger.info(f"Successfully wrote JSON file: {filepath}")
        return True
    except Exception as e:
        logger.error(f"Error writing JSON file '{filepath}': {e}", exc_info=True)
        return False


def get_file_size_mb(filepath: str) -> float:
    """
    Returns the size of a file in megabytes.

    Args:
        filepath (str): The path to the file.

    Returns:
        float: The file size in MB, or 0.0 if the file does not exist or an error occurs.
    """
    if not is_valid_filepath(filepath):
        return 0.0
    try:
        size_bytes = os.path.getsize(filepath)
        return size_bytes / (1024 * 1024)
    except OSError as e:
        logger.error(f"Error getting size of file '{filepath}': {e}", exc_info=True)
        return 0.0


def delete_file(filepath: str) -> bool:
    """
    Deletes a specified file.

    Args:
        filepath (str): The path to the file to delete.

    Returns:
        bool: True if the file was deleted or did not exist, False if an error occurred.
    """
    if not is_valid_filepath(filepath):
        logger.debug(f"Attempted to delete non-existent file (or not a file): {filepath}")
        return True # Considered successful if target doesn't exist
    try:
        os.remove(filepath)
        logger.info(f"Successfully deleted file: {filepath}")
        return True
    except OSError as e:
        logger.error(f"Error deleting file '{filepath}': {e}", exc_info=True)
        return False


# Example usage (for testing this module directly)
if __name__ == "__main__":
    from config import BASE_DIR # In a real scenario, config should be available

    # Override the basic logger for this example to make it more verbose
    logging.getLogger().setLevel(logging.DEBUG)
    logger.setLevel(logging.DEBUG)
    logger.info("--- Testing file_utils.py ---")

    test_dir = get_absolute_path("test_data_utils", BASE_DIR)
    ensure_directory_exists(test_dir)
    print(f"\nTest directory: {test_dir}")

    # Test text file operations
    test_txt_file = os.path.join(test_dir, "example.txt")
    write_text_file(test_txt_file, ["Line 1\n", "Line 2\n", "Line 3"])
    content = read_text_file(test_txt_file)
    print(f"Read from {test_txt_file}: {content}")
    assert content == ["Line 1\n", "Line 2\n", "Line 3"]
    assert is_valid_filepath(test_txt_file)
    print(f"File size: {get_file_size_mb(test_txt_file):.3f} MB")

    # Test JSON file operations
    test_json_file = os.path.join(test_dir, "config.json")
    test_data = {"setting1": "value1", "setting2": 123, "list_data": [1, 2, 3]}
    write_json_file(test_json_file, test_data)
    read_data = read_json_file(test_json_file)
    print(f"Read from {test_json_file}: {read_data}")
    assert read_data == test_data
    assert is_valid_filepath(test_json_file)

    # Test invalid file paths
    print(f"Is invalid_file.txt valid? {is_valid_filepath('invalid_file.txt')}")
    print(f"Is {test_dir} a valid file? {is_valid_filepath(test_dir)}")
    print(f"Is {test_dir} a valid directory? {is_valid_directory(test_dir)}")

    # Test filename/extension extraction
    print(f"Filename without ext: {get_filename_without_extension(test_txt_file)}")
    print(f"File extension: {get_file_extension(test_txt_file)}")

    # Clean up
    delete_file(test_txt_file)
    delete_file(test_json_file)
    try:
        os.rmdir(test_dir) # Only works if directory is empty
        logger.info(f"Cleaned up test directory: {test_dir}")
    except OSError as e:
        logger.warning(f"Could not remove test directory {test_dir}: {e}")

    logger.info("--- file_utils.py tests complete ---")