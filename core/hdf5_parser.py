import h5py
import numpy as np
import uuid
from datetime import datetime
from typing import Optional, Dict, Any

from core.spectrum_data import MapData
from core.errors import SparcnyxInvalidFileFormatError, SparcnyxFileError, SparcnyxDataError ,SparcnyxFileNotFoundError, SparcnyxFilePermissionsError 
from core.logger import get_logger
from utils.file_utils import is_valid_filepath , get_filename_without_extension

logger = get_logger(__name__)

class HDF5Parser:
    """
    A robust parser for HDF5 (.h5) files specifically structured for 2D LIBS mapping data.

    This class provides static methods to validate and extract spectral data,
    calibration, and positional metadata from HDF5 files according to the
    Sparcnyx Appendix A specification. It ensures data integrity, handles
    common errors gracefully, and logs detailed information.
    """

    # Define mandatory HDF5 paths according to Appendix A
    _DATA_CUBE_PATH: str = 'measurements/{timestamp}/libs/data'
    _CALIBRATION_PATH: str = 'measurements/{timestamp}/libs/calibration'
    _X_POS_PATH: str = 'measurements/{timestamp}/libs/metadata/X_pos'
    _Y_POS_PATH: str = 'measurements/{timestamp}/libs/metadata/Y_pos'
    _GLOBAL_METADATA_PATH: str = 'measurements/{timestamp}/global_metadata'
    _LIBS_GROUP_PATH: str = 'measurements/{timestamp}/libs'


    @staticmethod
    def _validate_h5_group(h5_file: h5py.File, path: str,
                           group_name: str, expected_type: str) -> None:
        """
        Internal helper to validate the existence and type of an HDF5 group or dataset.

        Args:
            h5_file (h5py.File): The opened HDF5 file object.
            path (str): The full path to the group or dataset within the HDF5 file.
            group_name (str): A human-readable name for the group/dataset being validated.
            expected_type (str): Expected type, 'group' or 'dataset'.

        Raises:
            SparcnyxInvalidFileFormatError: If the group/dataset is missing or of the wrong type.
        """
        if path not in h5_file:
            logger.error(f"HDF5 validation error: Required '{group_name}' not found at '{path}'.")
            raise SparcnyxInvalidFileFormatError(
                message=f"Missing critical data in HDF5 file: '{group_name}'.",
                details=f"Expected to find '{group_name}' at path '{path}' but it was not present.",
                expected_format=f"HDF5 with path '{path}' as {expected_type}"
            )
        item = h5_file[path]
        if expected_type == 'group' and not isinstance(item, h5py.Group):
            logger.error(f"HDF5 validation error: '{group_name}' at '{path}' is not a group.")
            raise SparcnyxInvalidFileFormatError(
                message=f"Invalid HDF5 structure: '{group_name}' is not a group.",
                details=f"Path '{path}' expected to be a group, but found type '{type(item)}'.",
                expected_format=f"HDF5 with path '{path}' as a group"
            )
        if expected_type == 'dataset' and not isinstance(item, h5py.Dataset):
            logger.error(f"HDF5 validation error: '{group_name}' at '{path}' is not a dataset.")
            raise SparcnyxInvalidFileFormatError(
                message=f"Invalid HDF5 structure: '{group_name}' is not a dataset.",
                details=f"Path '{path}' expected to be a dataset, but found type '{type(item)}'.",
                expected_format=f"HDF5 with path '{path}' as a dataset"
            )
        logger.debug(f"HDF5 validation: '{group_name}' at '{path}' confirmed as {expected_type}.")


    @staticmethod
    def _extract_timestamp_from_h5(h5_file: h5py.File) -> str:
        """
        Extracts the primary timestamp (e.g., '2024-06-10.14:47:13') from the 'measurements' group.
        Assumes there is exactly one timestamp group under 'measurements/'.

        Args:
            h5_file (h5py.File): The opened HDF5 file object.

        Returns:
            str: The extracted timestamp string.

        Raises:
            SparcnyxInvalidFileFormatError: If 'measurements' group is missing or contains
                                            zero or multiple timestamp groups.
        """
        measurements_path = 'measurements'
        HDF5Parser._validate_h5_group(h5_file, measurements_path, "Measurements Group", 'group')

        timestamps = list(h5_file[measurements_path].keys())
        if not timestamps:
            logger.error(f"HDF5 validation error: No timestamp groups found under '{measurements_path}'.")
            raise SparcnyxInvalidFileFormatError(
                message="No acquisition timestamp found in HDF5 file.",
                details=f"Expected a timestamp group under '{measurements_path}', but none were present. "
                        "The HDF5 file might be empty or malformed.",
                expected_format="HDF5 with a single timestamp group under '/measurements/'"
            )
        if len(timestamps) > 1:
            logger.warning(f"Multiple timestamp groups found under '{measurements_path}': {timestamps}. "
                           "Selecting the first one for processing.")
            # For now, we take the first, but in future, could prompt user or define a selection logic.
        
        selected_timestamp = timestamps[0]
        logger.info(f"Detected primary timestamp in HDF5 file: '{selected_timestamp}'.")
        return selected_timestamp

    @staticmethod
    def _parse_global_metadata(h5_file: h5py.File, timestamp: str) -> Dict[str, Any]:
        """
        Parses global metadata from the HDF5 file.

        Args:
            h5_file (h5py.File): The opened HDF5 file object.
            timestamp (str): The detected primary timestamp string.

        Returns:
            Dict[str, Any]: A dictionary containing global metadata.
        """
        global_metadata_path = HDF5Parser._GLOBAL_METADATA_PATH.format(timestamp=timestamp)
        metadata: Dict[str, Any] = {}

        if global_metadata_path in h5_file and isinstance(h5_file[global_metadata_path], h5py.Group):
            logger.debug(f"Found global metadata group at '{global_metadata_path}'. Parsing attributes.")
            for key, value in h5_file[global_metadata_path].attrs.items():
                metadata[key] = value
            for dataset_name in h5_file[global_metadata_path].keys():
                try:
                    dataset = h5_file[global_metadata_path][dataset_name]
                    # Attempt to load dataset as a scalar or simple array
                    if dataset.ndim == 0:
                        metadata[dataset_name] = dataset[()]
                    elif dataset.ndim == 1 and dataset.shape[0] < 100: # Heuristic for small array metadata
                        metadata[dataset_name] = dataset[:].tolist()
                    else:
                        logger.debug(f"Skipping large/complex dataset '{dataset_name}' in global_metadata.")
                except Exception as e:
                    logger.warning(f"Could not load metadata dataset '{dataset_name}' from '{global_metadata_path}': {e}")
            logger.info(f"Successfully parsed {len(metadata)} items of global metadata.")
        else:
            logger.warning(f"Global metadata group not found or is not a group at '{global_metadata_path}'. "
                           "Proceeding without global metadata.")
        return metadata


    @staticmethod
    def parse_h5_file(filepath: str) -> MapData:
        """
        Parses an HDF5 file containing 2D LIBS mapping data and returns a MapData object.

        This method strictly adheres to the Sparcnyx HDF5 file structure specification (Appendix A).
        It performs comprehensive validation of paths, data types, and array shapes.

        Args:
            filepath (str): The absolute path to the .h5 file.

        Returns:
            MapData: An object encapsulating the parsed 2D LIBS mapping data.

        Raises:
            SparcnyxFileNotFoundError: If the specified filepath does not exist.
            SparcnyxFilePermissionsError: If there are issues accessing the file.
            SparcnyxInvalidFileFormatError: If the HDF5 file structure or data within is invalid.
            SparcnyxDataError: For general issues with data integrity (e.g., shape mismatch).
            Exception: For any other unexpected errors during parsing.
        """
        if not is_valid_filepath(filepath):
            logger.error(f"Attempted to parse HDF5 file with invalid path: '{filepath}'.")
            raise SparcnyxFileNotFoundError(
                message=f"HDF5 file not found or path is invalid: '{filepath}'.",
                filepath=filepath
            )

        logger.info(f"Attempting to parse HDF5 file: '{filepath}'.")
        try:
            with h5py.File(filepath, 'r') as h5_file:
                timestamp = HDF5Parser._extract_timestamp_from_h5(h5_file)

                # Construct full paths using the extracted timestamp
                data_cube_full_path = HDF5Parser._DATA_CUBE_PATH.format(timestamp=timestamp)
                calibration_full_path = HDF5Parser._CALIBRATION_PATH.format(timestamp=timestamp)
                x_pos_full_path = HDF5Parser._X_POS_PATH.format(timestamp=timestamp)
                y_pos_full_path = HDF5Parser._Y_POS_PATH.format(timestamp=timestamp)
                libs_group_full_path = HDF5Parser._LIBS_GROUP_PATH.format(timestamp=timestamp)

                # Validate existence of critical datasets/groups
                HDF5Parser._validate_h5_group(h5_file, libs_group_full_path, "LIBS Group", 'group')
                HDF5Parser._validate_h5_group(h5_file, data_cube_full_path, "Data Cube", 'dataset')
                HDF5Parser._validate_h5_group(h5_file, calibration_full_path, "Calibration", 'dataset')
                HDF5Parser._validate_h5_group(h5_file, x_pos_full_path, "X-position", 'dataset')
                HDF5Parser._validate_h5_group(h5_file, y_pos_full_path, "Y-position", 'dataset')

                # Load data from HDF5 datasets
                data_cube_raw = h5_file[data_cube_full_path][:]
                calibration_raw = h5_file[calibration_full_path][:]
                x_pos_raw = h5_file[x_pos_full_path][:]
                y_pos_raw = h5_file[y_pos_full_path][:]

                # Type and shape validation for loaded arrays
                if not isinstance(data_cube_raw, np.ndarray) or data_cube_raw.ndim != 2:
                    raise SparcnyxInvalidFileFormatError(
                        message="Invalid 'data' dataset format.",
                        details=f"Expected 2D numpy array for data cube, got shape {data_cube_raw.shape}.",
                        filepath=filepath
                    )
                if not isinstance(calibration_raw, np.ndarray) or calibration_raw.ndim != 1:
                    raise SparcnyxInvalidFileFormatError(
                        message="Invalid 'calibration' dataset format.",
                        details=f"Expected 1D numpy array for calibration, got shape {calibration_raw.shape}.",
                        filepath=filepath
                    )
                if not isinstance(x_pos_raw, np.ndarray) or x_pos_raw.ndim != 1:
                    raise SparcnyxInvalidFileFormatError(
                        message="Invalid 'X_pos' dataset format.",
                        details=f"Expected 1D numpy array for X positions, got shape {x_pos_raw.shape}.",
                        filepath=filepath
                    )
                if not isinstance(y_pos_raw, np.ndarray) or y_pos_raw.ndim != 1:
                    raise SparcnyxInvalidFileFormatError(
                        message="Invalid 'Y_pos' dataset format.",
                        details=f"Expected 1D numpy array for Y positions, got shape {y_pos_raw.shape}.",
                        filepath=filepath
                    )

                num_spectra_data, num_wavelength_points_data = data_cube_raw.shape
                num_calibration_points = calibration_raw.shape[0]
                num_x_pos = x_pos_raw.shape[0]
                num_y_pos = y_pos_raw.shape[0]

                if num_wavelength_points_data != num_calibration_points:
                    raise SparcnyxDataError(
                        message="Wavelength points mismatch.",
                        details=f"Data cube has {num_wavelength_points_data} wavelength points, "
                                f"but calibration has {num_calibration_points}.",
                        filepath=filepath
                    )
                if not (num_spectra_data == num_x_pos == num_y_pos):
                    raise SparcnyxDataError(
                        message="Number of spectra mismatch.",
                        details=f"Data cube has {num_spectra_data} spectra, "
                                f"but X_pos has {num_x_pos} and Y_pos has {num_y_pos}.",
                        filepath=filepath
                    )

                # Parse global metadata
                global_metadata = HDF5Parser._parse_global_metadata(h5_file, timestamp)

                map_label = global_metadata.get('map_label', f"Map from {get_filename_without_extension(filepath)}")
                acquisition_time_str = global_metadata.get('acquisition_time', timestamp)
                try:
                    acquisition_time = datetime.fromisoformat(acquisition_time_str.replace('.', ':'))
                except ValueError:
                    logger.warning(f"Could not parse acquisition time '{acquisition_time_str}'. Using current time.")
                    acquisition_time = datetime.now()

                logger.info(f"Successfully loaded HDF5 file '{filepath}'. "
                            f"Contains {num_spectra_data} spectra, each with {num_wavelength_points_data} points.")

                return MapData(
                    data_cube=data_cube_raw,
                    calibration=calibration_raw,
                    x_pos=x_pos_raw,
                    y_pos=y_pos_raw,
                    map_label=map_label,
                    acquisition_time=acquisition_time,
                    original_filepath=filepath,
                    global_metadata=global_metadata
                )

        except FileNotFoundError as e:
            logger.error(f"HDF5 file not found: '{filepath}'. Details: {e}")
            raise SparcnyxFileNotFoundError(
                message=f"HDF5 file not found: '{filepath}'.",
                filepath=filepath,
                details=str(e)
            )
        except PermissionError as e:
            logger.error(f"Permission denied for HDF5 file: '{filepath}'. Details: {e}")
            raise SparcnyxFilePermissionsError(
                message=f"Permission denied to access HDF5 file: '{filepath}'.",
                filepath=filepath,
                details=str(e)
            )
        except SparcnyxInvalidFileFormatError as e:
            e.filepath = filepath # Ensure filepath is set for caught custom errors
            logger.error(f"Invalid HDF5 file format for '{filepath}'. Details: {e.details}")
            raise
        except SparcnyxDataError as e:
            e.filepath = filepath
            logger.error(f"Data integrity error in HDF5 file '{filepath}'. Details: {e.details}")
            raise
        except Exception as e:
            logger.critical(f"An unexpected error occurred while parsing HDF5 file '{filepath}'. Details: {e}",
                            exc_info=True)
            raise SparcnyxFileError(
                message=f"An unexpected error occurred while processing HDF5 file '{filepath}'.",
                details=str(e),
                filepath=filepath
            )