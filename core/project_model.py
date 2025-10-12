import json
import uuid
import os
from datetime import datetime
from typing import Dict, Any, Optional, List, Type, Union
import pickle # For efficient serialization of numpy arrays and complex objects

from config import APP_NAME, APP_VERSION, DEFAULT_PROJECT_DIR_NAME, DEFAULT_DATA_DIR
from core.spectrum_data import SpectrumData, MapData
from core.errors import (
    SparcnyxError, SparcnyxFileError, SparcnyxFileNotFoundError,
    SparcnyxInvalidFileFormatError, SparcnyxInvalidDataError, SparcnyxConfigurationError
)
from core.logger import get_logger
from utils.file_utils import (
    ensure_directory_exists, get_absolute_path,
    get_filename_without_extension, read_text_file, write_text_file
)

logger = get_logger(__name__)

class ProjectDataEncoder(json.JSONEncoder):
   
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        if isinstance(obj, uuid.UUID):
            return str(obj)
        if isinstance(obj, (SpectrumData, MapData)):
            # Store only UID and type for deferred binary serialization
            return {"__sparcnyx_obj__": True, "uid": str(obj.uid), "type": obj.__class__.__name__}
        return super().default(obj)

class Project:
    """
    Manages the complete state of a Sparcnyx analysis project.

    This class encapsulates all data, processing settings, analysis results,
    and metadata associated with a LIBS analysis session. It supports
    creation, saving, and loading of projects using a custom `.sparcnyx-proj`
    file format. This format combines a JSON manifest (for metadata and
    references) with binary pickled files (for efficient storage of large
    NumPy arrays and complex Python objects).
    """

    _PROJECT_FILE_EXTENSION: str = ".sparcnyx-proj"
    _MANIFEST_FILENAME: str = "project_manifest.json"
    _DATA_STORAGE_DIR_NAME: str = "sparcnyx_data"

    def __init__(self, name: str, project_dir: Optional[str] = None):
        """
        Initializes a new Sparcnyx project.

        Args:
            name (str): The human-readable name of the project.
            project_dir (Optional[str]): The base directory where the project will be saved.
                                        If None, a default directory will be determined.
        """
        if not name or not isinstance(name, str):
            raise SparcnyxInvalidDataError(
                message="Project name must be a non-empty string.",
                parameter="name", value=name
            )

        self.uid: uuid.UUID = uuid.uuid4()
        self.name: str = name
        self.created_at: datetime = datetime.now()
        self.last_saved_at: Optional[datetime] = None
        self._project_base_dir: Optional[str] = None # Root directory for this project

        # Initialize core components (placeholders for now)
        self.spectra: Dict[str, SpectrumData] = {}  # {UID: SpectrumData}
        self.maps: Dict[str, MapData] = {}          # {UID: MapData}
        self.preprocessing_pipelines: Dict[str, Any] = {} # {spectrum_uid: pipeline_object}
        self.peak_lists: Dict[str, Any] = {}          # {spectrum_uid: list_of_peaks}
        self.fit_results: Dict[str, Any] = {}         # {peak_uid: fit_result_object}
        self.chemometric_results: Dict[str, Any] = {} # {analysis_uid: chem_result_object}
        self.custom_databases: Dict[str, Any] = {}    # {db_name: db_content}
        self.project_metadata: Dict[str, Any] = {
            "application": APP_NAME,
            "app_version": APP_VERSION,
            "project_name": self.name,
            "project_uid": str(self.uid),
            "created_at": self.created_at.isoformat()
        }

        # Set project directory, ensuring it's an absolute path
        self.project_base_dir = project_dir # Uses property setter for validation and setup

        logger.info(f"New project '{self.name}' (UID: {self.uid}) initialized in '{self.project_base_dir}'.")

    @property
    def project_base_dir(self) -> str:
        """
        Gets the absolute path to the project's root directory.
        If not set, it defaults to a standard Sparcnyx projects location.
        """
        if self._project_base_dir is None:
            # Fallback to a default directory if not explicitly set
            default_base = os.path.join(
                get_absolute_path(DEFAULT_DATA_DIR),
                DEFAULT_PROJECT_DIR_NAME,
                f"{self.name}-{str(self.uid)[:8]}" # Unique subfolder
            )
            ensure_directory_exists(default_base)
            self._project_base_dir = default_base
            logger.debug(f"Project base directory defaulted to '{self._project_base_dir}'.")
        return self._project_base_dir

    @project_base_dir.setter
    def project_base_dir(self, path: Optional[str]):
        """
        Sets the absolute path for the project's root directory.
        Creates the directory if it doesn't exist.
        """
        if path is None:
            self._project_base_dir = None # Allow property to re-evaluate default
            return

        abs_path = os.path.abspath(path)
        if not ensure_directory_exists(abs_path):
            raise SparcnyxFileError(
                message=f"Could not create or access project directory: '{abs_path}'.",
                details="Ensure you have write permissions to the specified location.",
                filepath=abs_path
            )
        self._project_base_dir = abs_path
        logger.debug(f"Project base directory set to '{self._project_base_dir}'.")

    @property
    def _manifest_filepath(self) -> str:
        """Returns the full path to the project manifest file."""
        return os.path.join(self.project_base_dir, self._MANIFEST_FILENAME)

    @property
    def _data_storage_dir(self) -> str:
        """Returns the full path to the directory for binary data storage."""
        path = os.path.join(self.project_base_dir, self._DATA_STORAGE_DIR_NAME)
        ensure_directory_exists(path) # Ensure this directory exists when accessed
        return path

    def _get_binary_filepath(self, obj_uid: uuid.UUID, obj_type_name: str) -> str:
        """Generates a unique path for a binary serialized object."""
        return os.path.join(self._data_storage_dir, f"{obj_type_name}_{str(obj_uid)}.pkl")

    def add_spectrum(self, spectrum: SpectrumData) -> None:
        """Adds a SpectrumData object to the project."""
        if not isinstance(spectrum, SpectrumData):
            raise SparcnyxInvalidDataError(
                message="Only SpectrumData objects can be added.",
                parameter="spectrum", value=type(spectrum)
            )
        if str(spectrum.uid) in self.spectra:
            logger.warning(f"Spectrum with UID {spectrum.uid} already exists in project. Overwriting.")
        self.spectra[str(spectrum.uid)] = spectrum
        logger.info(f"Spectrum '{spectrum.label}' (UID: {spectrum.uid}) added to project '{self.name}'.")
        self.mark_as_modified()

    def add_map(self, map_data: MapData) -> None:
        """Adds a MapData object to the project."""
        if not isinstance(map_data, MapData):
            raise SparcnyxInvalidDataError(
                message="Only MapData objects can be added.",
                parameter="map_data", value=type(map_data)
            )
        if str(map_data.uid) in self.maps:
            logger.warning(f"MapData with UID {map_data.uid} already exists in project. Overwriting.")
        self.maps[str(map_data.uid)] = map_data
        logger.info(f"MapData '{map_data.map_label}' (UID: {map_data.uid}) added to project '{self.name}'.")
        self.mark_as_modified()

    def get_spectrum(self, uid: str) -> Optional[SpectrumData]:
        """Retrieves a SpectrumData object by its UID."""
        return self.spectra.get(uid)

    def get_map(self, uid: str) -> Optional[MapData]:
        """Retrieves a MapData object by its UID."""
        return self.maps.get(uid)

    def remove_spectrum(self, uid: str) -> bool:
        """Removes a SpectrumData object from the project by its UID."""
        if uid in self.spectra:
            del self.spectra[uid]
            # Also remove associated pipeline, peaks, fits
            self.preprocessing_pipelines.pop(uid, None)
            self.peak_lists.pop(uid, None)
            # Future: iterate through fit_results and remove fits related to this spectrum's peaks
            logger.info(f"Spectrum UID {uid} and associated data removed from project '{self.name}'.")
            self.mark_as_modified()
            return True
        logger.warning(f"Attempted to remove non-existent spectrum with UID {uid}.")
        return False

    def remove_map(self, uid: str) -> bool:
        """Removes a MapData object from the project by its UID."""
        if uid in self.maps:
            del self.maps[uid]
            # Future: remove any chemometric results linked to this map
            logger.info(f"MapData UID {uid} and associated data removed from project '{self.name}'.")
            self.mark_as_modified()
            return True
        logger.warning(f"Attempted to remove non-existent map with UID {uid}.")
        return False


    def mark_as_modified(self):
        """Updates the last_saved_at timestamp to indicate project changes."""
        self.last_saved_at = datetime.now()
        self.project_metadata["last_saved_at"] = self.last_saved_at.isoformat()
        logger.debug(f"Project '{self.name}' marked as modified at {self.last_saved_at}.")

    def save(self) -> None:
        """
        Saves the entire project state to the designated project directory.
        Creates a directory structure for the project if it doesn't exist.
        The project state is saved in two parts:
        1. A JSON manifest (`project_manifest.json`) containing metadata and references.
        2. Binary pickled files for large data objects (SpectrumData, MapData) in a sub-directory.
        """
        if not self.project_base_dir:
            raise SparcnyxConfigurationError(
                message="Project directory is not set. Cannot save project.",
                details="Ensure the project has a valid base directory before saving."
            )

        # Ensure project base directory and data storage directory exist
        if not ensure_directory_exists(self.project_base_dir):
             raise SparcnyxFileError(
                message=f"Failed to create project directory '{self.project_base_dir}'.",
                details="Check permissions or disk space."
            )
        if not ensure_directory_exists(self._data_storage_dir):
            raise SparcnyxFileError(
                message=f"Failed to create data storage directory '{self._data_storage_dir}'.",
                details="Check permissions or disk space."
            )

        # Update metadata before saving
        self.project_metadata["project_name"] = self.name
        self.project_metadata["project_uid"] = str(self.uid)
        self.project_metadata["last_saved_at"] = datetime.now().isoformat()

        manifest_content: Dict[str, Any] = {
            "metadata": self.project_metadata,
            "spectra_uids": list(self.spectra.keys()),
            "maps_uids": list(self.maps.keys()),
            "preprocessing_pipelines_uids": list(self.preprocessing_pipelines.keys()),
            "peak_lists_uids": list(self.peak_lists.keys()),
            "fit_results_uids": list(self.fit_results.keys()), # This needs refinement later
            "chemometric_results_uids": list(self.chemometric_results.keys()), # This needs refinement later
            "custom_databases_names": list(self.custom_databases.keys()),
            # Add placeholders for other components as they are defined
        }

        try:
            # 1. Serialize large data objects (SpectrumData, MapData) to binary files
            self._save_binary_data(self.spectra.values(), SpectrumData.__name__)
            self._save_binary_data(self.maps.values(), MapData.__name__)
            # Future: Add saving for preprocessing_pipelines, peak_lists, fit_results, etc.

            # 2. Save JSON manifest
            manifest_filepath = self._manifest_filepath
            manifest_str = json.dumps(manifest_content, indent=4, cls=ProjectDataEncoder)
            if not write_text_file(manifest_filepath, manifest_str):
                raise SparcnyxFileError(
                    message=f"Failed to write project manifest to '{manifest_filepath}'.",
                    filepath=manifest_filepath
                )

            self.last_saved_at = datetime.now()
            logger.info(f"Project '{self.name}' (UID: {self.uid}) successfully saved to '{self.project_base_dir}'.")

        except SparcnyxError:
            # Re-raise Sparcnyx custom errors
            raise
        except Exception as e:
            logger.critical(f"An unexpected error occurred while saving project '{self.name}'. Details: {e}",
                            exc_info=True)
            raise SparcnyxFileError(
                message=f"An unexpected error occurred during project save for '{self.name}'.",
                details=str(e)
            )

    def _save_binary_data(self, objects: List[Union[SpectrumData, MapData]], obj_type_name: str) -> None:
        """
        Helper method to serialize a list of Sparcnyx data objects to individual binary files.
        """
        for obj in objects:
            filepath = self._get_binary_filepath(obj.uid, obj_type_name)
            try:
                with open(filepath, 'wb') as f:
                    pickle.dump(obj, f)
                logger.debug(f"Saved binary data for {obj_type_name} UID {obj.uid} to '{filepath}'.")
            except Exception as e:
                logger.error(f"Failed to save binary data for {obj_type_name} UID {obj.uid} to '{filepath}'. "
                             f"Details: {e}")
                raise SparcnyxFileError(
                    message=f"Failed to save {obj_type_name} data for UID {obj.uid}.",
                    details=f"Error: {e}",
                    filepath=filepath
                )

    @classmethod
    def load(cls, project_filepath_or_dir: str) -> 'Project':
        """
        Loads a Sparcnyx project from a specified `.sparcnyx-proj` file or project directory.

        Args:
            project_filepath_or_dir (str): The path to the `.sparcnyx-proj` file (manifest)
                                            or the root directory of the project.

        Returns:
            Project: The loaded Project object.

        Raises:
            SparcnyxFileNotFoundError: If the project file/directory is not found.
            SparcnyxInvalidFileFormatError: If the project file structure is invalid.
            SparcnyxDataError: If loaded data is inconsistent or corrupt.
            Exception: For any other unexpected errors during loading.
        """
        abs_path = os.path.abspath(project_filepath_or_dir)

        project_base_dir: str
        manifest_filepath: str

        if os.path.isfile(abs_path) and abs_path.endswith(cls._PROJECT_FILE_EXTENSION):
            # User provided the (archived) project file
            # Future: Unpack this into a temporary directory
            # For now, we assume the user provides the *directory* containing project_manifest.json
            logger.warning("Loading directly from '.sparcnyx-proj' archive files is not yet fully implemented. "
                           "Please provide the project directory containing 'project_manifest.json'.")
            raise NotImplementedError(
                "Loading from '.sparcnyx-proj' archive files is not yet implemented. "
                "Please provide the project directory instead."
            )
        elif os.path.isdir(abs_path):
            project_base_dir = abs_path
            manifest_filepath = os.path.join(project_base_dir, cls._MANIFEST_FILENAME)
        else:
            raise SparcnyxFileNotFoundError(
                message=f"Project file or directory not found: '{project_filepath_or_dir}'.",
                filepath=project_filepath_or_dir
            )

        if not os.path.exists(manifest_filepath):
            raise SparcnyxFileNotFoundError(
                message=f"Project manifest file '{cls._MANIFEST_FILENAME}' not found in '{project_base_dir}'.",
                details="This directory might not be a valid Sparcnyx project.",
                filepath=manifest_filepath
            )

        logger.info(f"Attempting to load project from '{project_base_dir}'.")
        try:
            # 1. Load JSON manifest
            manifest_content_str = read_text_file(manifest_filepath)
            if manifest_content_str is None:
                raise SparcnyxFileError(
                    message=f"Could not read project manifest from '{manifest_filepath}'.",
                    filepath=manifest_filepath
                )
            manifest = json.loads("".join(manifest_content_str))

            metadata = manifest.get("metadata", {})
            project_name = metadata.get("project_name", "Unnamed Project")
            project_uid_str = metadata.get("project_uid")

            if project_uid_str:
                try:
                    project_uid = uuid.UUID(project_uid_str)
                except ValueError:
                    logger.warning(f"Invalid UUID in manifest: '{project_uid_str}'. Generating new UID.")
                    project_uid = uuid.uuid4()
            else:
                project_uid = uuid.uuid4()

            # Initialize a new Project instance with the loaded name and directory
            project = cls(name=project_name, project_dir=project_base_dir)
            project.uid = project_uid # Override with loaded UID
            project.project_metadata = metadata
            project.created_at = datetime.fromisoformat(metadata.get("created_at", datetime.now().isoformat()))
            if "last_saved_at" in metadata:
                project.last_saved_at = datetime.fromisoformat(metadata["last_saved_at"])

            # 2. Load binary data objects
            project._load_binary_data(manifest.get("spectra_uids", []), SpectrumData, project.spectra)
            project._load_binary_data(manifest.get("maps_uids", []), MapData, project.maps)
            # Future: Load preprocessing_pipelines, peak_lists, fit_results, etc.

            logger.info(f"Project '{project.name}' (UID: {project.uid}) successfully loaded from '{project_base_dir}'.")
            return project

        except json.JSONDecodeError as e:
            logger.error(f"Failed to decode JSON manifest '{manifest_filepath}'. Details: {e}")
            raise SparcnyxInvalidFileFormatError(
                message=f"Corrupt or invalid project manifest file: '{manifest_filepath}'.",
                details=str(e),
                filepath=manifest_filepath,
                expected_format="JSON"
            )
        except SparcnyxError:
            raise # Re-raise custom errors
        except Exception as e:
            logger.critical(f"An unexpected error occurred while loading project from '{project_base_dir}'. Details: {e}",
                            exc_info=True)
            raise SparcnyxFileError(
                message=f"An unexpected error occurred during project load for '{project_name}'.",
                details=str(e),
                filepath=project_base_dir
            )

    def _load_binary_data(self, uids: List[str], obj_type: Type[Union[SpectrumData, MapData]], target_dict: Dict[str, Any]) -> None:
        """
        Helper method to deserialize binary data objects from files.
        """
        for uid_str in uids:
            try:
                obj_uid = uuid.UUID(uid_str)
                filepath = self._get_binary_filepath(obj_uid, obj_type.__name__)
                if not os.path.exists(filepath):
                    logger.warning(f"Binary data file for {obj_type.__name__} UID {uid_str} not found at '{filepath}'. Skipping.")
                    continue

                with open(filepath, 'rb') as f:
                    obj = pickle.load(f)
                if not isinstance(obj, obj_type):
                    raise TypeError(f"Loaded object is not of expected type {obj_type.__name__}, got {type(obj)}.")
                target_dict[uid_str] = obj
                logger.debug(f"Loaded binary data for {obj_type.__name__} UID {uid_str} from '{filepath}'.")
            except Exception as e:
                logger.error(f"Failed to load binary data for {obj_type.__name__} UID {uid_str} from '{filepath}'. "
                             f"Details: {e}")
                # Depending on severity, could re-raise or just log and continue.
                # For now, we log and skip this specific object to allow partial loading.


    def __str__(self) -> str:
        """Human-readable representation of the project."""
        status = " (unsaved changes)" if self.last_saved_at is None else ""
        return f"Sparcnyx Project: '{self.name}' [UID: {str(self.uid)[:8]}{status}]"

    def __repr__(self) -> str:
        """Unambiguous representation of the project."""
        return (f"Project(name='{self.name}', uid='{self.uid}', "
                f"spectra_count={len(self.spectra)}, maps_count={len(self.maps)})")