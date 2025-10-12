import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple
from datetime import datetime
import uuid
import json

from core.errors import SparcnyxInvalidDataError, SparcnyxProcessingError
from core.logger import get_logger

logger = get_logger(__name__)

# Type aliases for clarity and flexibility
NumericArray = Union[np.ndarray, List[float]]


class SpectrumData:
    """
    Represents a single 1D LIBS spectrum with its wavelength and intensity data,
    along with associated metadata.

    This class provides a robust, self-contained structure for a spectrum,
    handling data integrity, basic transformations, and metadata management.
    It's designed to be the foundational unit for all 1D spectral analysis
    within Sparcnyx.
    """

    def __init__(self,
                 wavelength: NumericArray,
                 intensity: NumericArray,
                 label: Optional[str] = None,
                 acquisition_time: Optional[datetime] = None,
                 original_filepath: Optional[str] = None,
                 metadata: Optional[Dict[str, Any]] = None,
                 uid: Optional[str] = None):
        """
        Initializes a SpectrumData object.

        Args:
            wavelength (NumericArray): 1D array of wavelength values.
            intensity (NumericArray): 1D array of intensity values, corresponding to wavelengths.
            label (Optional[str]): A human-readable label for the spectrum (e.g., sample name).
                                    If None, a default label will be generated.
            acquisition_time (Optional[datetime]): Timestamp when the spectrum was acquired.
                                                   Defaults to current time if None.
            original_filepath (Optional[str]): Path to the file from which this spectrum was loaded.
            metadata (Optional[Dict[str, Any]]): A dictionary for additional, arbitrary metadata.
            uid (Optional[str]): A unique identifier for the spectrum. If None, a UUID4 will be generated.

        Raises:
            SparcnyxInvalidDataError: If wavelength or intensity data is invalid or mismatched.
        """
        if not isinstance(wavelength, (np.ndarray, list)) or not isinstance(intensity, (np.ndarray, list)):
            raise SparcnyxInvalidDataError(
                message="Wavelength and intensity must be numpy arrays or lists.",
                details=f"Received wavelength type: {type(wavelength)}, intensity type: {type(intensity)}"
            )

        self._wavelength = np.asarray(wavelength, dtype=np.float64)
        self._intensity = np.asarray(intensity, dtype=np.float64)

        if self._wavelength.shape != self._intensity.shape:
            raise SparcnyxInvalidDataError(
                message="Wavelength and intensity arrays must have the same shape.",
                details=f"Wavelength shape: {self._wavelength.shape}, Intensity shape: {self._intensity.shape}"
            )
        if self._wavelength.ndim != 1:
            raise SparcnyxInvalidDataError(
                message="Wavelength and intensity arrays must be 1-dimensional.",
                details=f"Received wavelength dimensions: {self._wavelength.ndim}, intensity dimensions: {self._intensity.ndim}"
            )
        if self._wavelength.size == 0:
            raise SparcnyxInvalidDataError(message="Spectrum arrays cannot be empty.")

        # Ensure intensities are non-negative, clamp if necessary and warn.
        if np.any(self._intensity < 0):
            logger.warning(f"Spectrum '{label or 'Unnamed'}' contains negative intensity values. Clamping to zero.")
            self._intensity[self._intensity < 0] = 0.0

        self.uid: str = uid if uid else str(uuid.uuid4())
        self.label: str = label if label else f"Spectrum-{self.uid[:8]}"
        self.acquisition_time: datetime = acquisition_time if acquisition_time else datetime.now()
        self.original_filepath: Optional[str] = original_filepath

        # Deep copy metadata to prevent external modification
        self._metadata: Dict[str, Any] = json.loads(json.dumps(metadata)) if metadata else {}

        logger.debug(f"SpectrumData initialized: '{self.label}' (UID: {self.uid[:8]}) with {self.num_points} points.")

    @property
    def wavelength(self) -> np.ndarray:
        """Returns the wavelength array (read-only)."""
        return self._wavelength.copy() # Return a copy to ensure immutability

    @property
    def intensity(self) -> np.ndarray:
        """Returns the intensity array (read-only)."""
        return self._intensity.copy() # Return a copy to ensure immutability

    @property
    def num_points(self) -> int:
        """Returns the number of data points in the spectrum."""
        return self._wavelength.size

    @property
    def wavelength_range(self) -> Tuple[float, float]:
        """Returns the (min, max) wavelength range."""
        return float(self._wavelength.min()), float(self._wavelength.max())

    def get_metadata(self, key: Optional[str] = None) -> Union[Any, Dict[str, Any]]:
        """
        Retrieves a specific metadata value or the entire metadata dictionary.

        Args:
            key (Optional[str]): The key of the metadata item to retrieve. If None,
                                 the entire metadata dictionary is returned.

        Returns:
            Union[Any, Dict[str, Any]]: The value associated with the key, or the
                                        full metadata dictionary. Returns None if key not found.
        """
        if key is None:
            return json.loads(json.dumps(self._metadata)) # Return deep copy
        return self._metadata.get(key)

    def set_metadata(self, key: str, value: Any) -> None:
        """
        Sets or updates a metadata item.

        Args:
            key (str): The key for the metadata item.
            value (Any): The value to store.
        """
        self._metadata[key] = value
        logger.debug(f"Metadata '{key}' set for spectrum '{self.label}' (UID: {self.uid[:8]})")

    def __len__(self) -> int:
        """Returns the number of data points."""
        return self.num_points

    def __str__(self) -> str:
        """Returns a human-readable string representation of the spectrum."""
        return (f"SpectrumData(Label: '{self.label}', Points: {self.num_points}, "
                f"Range: {self.wavelength_range[0]:.2f}-{self.wavelength_range[1]:.2f} nm)")

    def __repr__(self) -> str:
        """Returns an unambiguous string representation for debugging."""
        return (f"SpectrumData(uid='{self.uid}', label='{self.label}', "
                f"num_points={self.num_points}, acquisition_time={self.acquisition_time.isoformat()!r})")


class MapData:
    """
    Represents 2D LIBS mapping data, consisting of a cube of spectra
    (intensity data), a common wavelength axis, and associated X-Y coordinates
    for each spectrum in the map.

    This class is designed to handle the complexities of spatially resolved
    spectral data, providing methods for accessing individual spectra,
    managing spatial metadata, and preparing data for 2D mapping visualizations.
    """

    def __init__(self,
                 data_cube: np.ndarray,
                 calibration: NumericArray,
                 x_pos: NumericArray,
                 y_pos: NumericArray,
                 map_label: Optional[str] = None,
                 acquisition_time: Optional[datetime] = None,
                 original_filepath: Optional[str] = None,
                 global_metadata: Optional[Dict[str, Any]] = None,
                 uid: Optional[str] = None):
        """
        Initializes a MapData object.

        Args:
            data_cube (np.ndarray): 2D array of intensity data, shape (N, M),
                                    where N is the number of spectra and M is the
                                    number of wavelength points per spectrum.
            calibration (NumericArray): 1D array of wavelength values, length M.
            x_pos (NumericArray): 1D array of X-coordinates for each of the N spectra.
            y_pos (NumericArray): 1D array of Y-coordinates for each of the N spectra.
            map_label (Optional[str]): A human-readable label for the map.
                                       If None, a default label will be generated.
            acquisition_time (Optional[datetime]): Timestamp when the map was acquired.
                                                   Defaults to current time if None.
            original_filepath (Optional[str]): Path to the HDF5 file from which this map was loaded.
            global_metadata (Optional[Dict[str, Any]]): A dictionary for additional,
                                                         map-wide arbitrary metadata.
            uid (Optional[str]): A unique identifier for the map. If None, a UUID4 will be generated.

        Raises:
            SparcnyxInvalidDataError: If input arrays have incorrect shapes or types.
        """
        if not isinstance(data_cube, np.ndarray) or data_cube.ndim != 2:
            raise SparcnyxInvalidDataError(
                message="Data cube must be a 2-dimensional numpy array (N spectra, M wavelength points).",
                details=f"Received data_cube dimensions: {data_cube.ndim}, shape: {data_cube.shape}"
            )

        self._data_cube = np.asarray(data_cube, dtype=np.float64)
        self._calibration = np.asarray(calibration, dtype=np.float64)
        self._x_pos = np.asarray(x_pos, dtype=np.float64)
        self._y_pos = np.asarray(y_pos, dtype=np.float64)

        n_spectra, m_wavelength_points = self._data_cube.shape

        if self._calibration.shape != (m_wavelength_points,):
            raise SparcnyxInvalidDataError(
                message="Calibration (wavelength) array length must match data cube's second dimension (M).",
                details=f"Calibration length: {self._calibration.size}, Expected M: {m_wavelength_points}"
            )
        if self._x_pos.shape != (n_spectra,) or self._y_pos.shape != (n_spectra,):
            raise SparcnyxInvalidDataError(
                message="X/Y position arrays length must match data cube's first dimension (N).",
                details=f"X_pos length: {self._x_pos.size}, Y_pos length: {self._y_pos.size}, Expected N: {n_spectra}"
            )
        if n_spectra == 0 or m_wavelength_points == 0:
            raise SparcnyxInvalidDataError(message="Data cube cannot be empty.")

        # Ensure intensities are non-negative
        if np.any(self._data_cube < 0):
            logger.warning(f"Map '{map_label or 'Unnamed'}' contains negative intensity values. Clamping to zero.")
            self._data_cube[self._data_cube < 0] = 0.0

        self.uid: str = uid if uid else str(uuid.uuid4())
        self.map_label: str = map_label if map_label else f"Map-{self.uid[:8]}"
        self.acquisition_time: datetime = acquisition_time if acquisition_time else datetime.now()
        self.original_filepath: Optional[str] = original_filepath

        # Deep copy metadata
        self._global_metadata: Dict[str, Any] = json.loads(json.dumps(global_metadata)) if global_metadata else {}

        logger.debug(f"MapData initialized: '{self.map_label}' (UID: {self.uid[:8]}) "
                     f"with {self.num_spectra} spectra, {self.num_wavelength_points} points each.")

    @property
    def data_cube(self) -> np.ndarray:
        """Returns the 2D intensity data cube (read-only)."""
        return self._data_cube.copy() # Return a copy to ensure immutability

    @property
    def calibration(self) -> np.ndarray:
        """Returns the common wavelength axis (read-only)."""
        return self._calibration.copy() # Return a copy to ensure immutability

    @property
    def x_pos(self) -> np.ndarray:
        """Returns the X-coordinates for each spectrum (read-only)."""
        return self._x_pos.copy() # Return a copy

    @property
    def y_pos(self) -> np.ndarray:
        """Returns the Y-coordinates for each spectrum (read-only)."""
        return self._y_pos.copy() # Return a copy

    @property
    def num_spectra(self) -> int:
        """Returns the number of spectra in the map."""
        return self._data_cube.shape[0]

    @property
    def num_wavelength_points(self) -> int:
        """Returns the number of wavelength points per spectrum."""
        return self._data_cube.shape[1]

    @property
    def wavelength_range(self) -> Tuple[float, float]:
        """Returns the (min, max) wavelength range of the calibration."""
        return float(self._calibration.min()), float(self._calibration.max())

    def get_spectrum_by_index(self, index: int) -> SpectrumData:
        """
        Retrieves a single SpectrumData object from the map by its index.

        Args:
            index (int): The 0-based index of the spectrum to retrieve.

        Returns:
            SpectrumData: A new SpectrumData object for the specified index.

        Raises:
            IndexError: If the index is out of bounds.
            SparcnyxProcessingError: If internal data is inconsistent.
        """
        if not (0 <= index < self.num_spectra):
            raise IndexError(f"Spectrum index {index} out of bounds for map with {self.num_spectra} spectra.")
        try:
            return SpectrumData(
                wavelength=self._calibration,
                intensity=self._data_cube[index, :],
                label=f"{self.map_label}_Spectrum_{index}",
                acquisition_time=self.acquisition_time,
                original_filepath=self.original_filepath,
                metadata={
                    "map_uid": self.uid,
                    "map_label": self.map_label,
                    "spectrum_index_in_map": index,
                    "x_pos": self._x_pos[index],
                    "y_pos": self._y_pos[index],
                    **self.get_global_metadata() # Include global metadata
                },
                uid=f"{self.uid}_spec_{index}" # Derive UID for individual spectrum
            )
        except Exception as e:
            raise SparcnyxProcessingError(
                message=f"Failed to extract spectrum at index {index} from MapData.",
                details=str(e)
            ) from e

    def get_global_metadata(self, key: Optional[str] = None) -> Union[Any, Dict[str, Any]]:
        """
        Retrieves a specific global metadata value or the entire global metadata dictionary.

        Args:
            key (Optional[str]): The key of the metadata item to retrieve. If None,
                                 the entire metadata dictionary is returned.

        Returns:
            Union[Any, Dict[str, Any]]: The value associated with the key, or the
                                        full metadata dictionary. Returns None if key not found.
        """
        if key is None:
            return json.loads(json.dumps(self._global_metadata)) # Return deep copy
        return self._global_metadata.get(key)

    def set_global_metadata(self, key: str, value: Any) -> None:
        """
        Sets or updates a global metadata item for the map.

        Args:
            key (str): The key for the metadata item.
            value (Any): The value to store.
        """
        self._global_metadata[key] = value
        logger.debug(f"Global metadata '{key}' set for map '{self.map_label}' (UID: {self.uid[:8]})")

    def __len__(self) -> int:
        """Returns the number of spectra in the map."""
        return self.num_spectra

    def __str__(self) -> str:
        """Returns a human-readable string representation of the map data."""
        return (f"MapData(Label: '{self.map_label}', Spectra: {self.num_spectra}, "
                f"Wavelength Points: {self.num_wavelength_points}, "
                f"Range: {self.wavelength_range[0]:.2f}-{self.wavelength_range[1]:.2f} nm)")

    def __repr__(self) -> str:
        """Returns an unambiguous string representation for debugging."""
        return (f"MapData(uid='{self.uid}', map_label='{self.map_label}', "
                f"num_spectra={self.num_spectra}, num_wavelength_points={self.num_wavelength_points}, "
                f"acquisition_time={self.acquisition_time.isoformat()!r})")


# Example Usage (for demonstration, remove in final production)
if __name__ == '__main__':
    from datetime import timedelta
    print("--- Testing SpectrumData ---")

    # Valid SpectrumData
    try:
        w = np.linspace(200, 800, 1000)
        i = np.sin(w / 50) * np.exp(-(w - 500)**2 / (2 * 100**2)) + np.random.rand(1000) * 0.1
        spectrum1 = SpectrumData(w, i, label="Sample A", metadata={"operator": "John Doe"})
        print(spectrum1)
        print(f"Num points: {spectrum1.num_points}")
        print(f"Wavelength range: {spectrum1.wavelength_range}")
        print(f"Metadata: {spectrum1.get_metadata()}")
        spectrum1.set_metadata("gain_setting", 1.5)
        print(f"Updated Metadata: {spectrum1.get_metadata('gain_setting')}")

        # Accessing properties returns copies
        w_copy = spectrum1.wavelength
        w_copy[0] = 0 # This should not affect original spectrum1._wavelength
        assert spectrum1.wavelength[0] != 0
        print("SpectrumData immutability test passed.")

        # Test negative intensity clamping
        w_neg = np.linspace(10, 20, 5)
        i_neg = np.array([1, 2, -1, 4, -0.5])
        spectrum_neg_test = SpectrumData(w_neg, i_neg, label="Negative Test")
        print(f"Original intensity with negative values: {i_neg}")
        print(f"Clamped intensity: {spectrum_neg_test.intensity}")
        assert np.all(spectrum_neg_test.intensity >= 0)

    except SparcnyxInvalidDataError as e:
        print(f"Error creating SpectrumData: {e.message}")
    except Exception as e:
        print(f"Unexpected error: {e}")

    # Invalid SpectrumData (mismatched shapes)
    try:
        w = np.linspace(200, 800, 1000)
        i = np.random.rand(999) # Mismatched
        SpectrumData(w, i, label="Invalid Shape")
    except SparcnyxInvalidDataError as e:
        print(f"\nCaught expected error (Invalid Shape): {e.message}")

    # Invalid SpectrumData (empty arrays)
    try:
        SpectrumData([], [], label="Empty Data")
    except SparcnyxInvalidDataError as e:
        print(f"Caught expected error (Empty Data): {e.message}")


    print("\n--- Testing MapData ---")

    # Valid MapData
    try:
        num_spectra = 100
        num_wavelengths = 500
        data_cube = np.random.rand(num_spectra, num_wavelengths) * 100
        calibration = np.linspace(200, 900, num_wavelengths)
        x_positions = np.random.rand(num_spectra) * 10
        y_positions = np.random.rand(num_spectra) * 10

        map_data1 = MapData(data_cube, calibration, x_positions, y_positions,
                            map_label="Area Scan 1",
                            global_metadata={"scan_type": "raster", "resolution": "100x100um"})
        print(map_data1)
        print(f"Num spectra: {map_data1.num_spectra}")
        print(f"Num wavelength points: {map_data1.num_wavelength_points}")
        print(f"Global Metadata: {map_data1.get_global_metadata()}")

        map_data1.set_global_metadata("operator", "Jane Doe")
        print(f"Updated Global Metadata: {map_data1.get_global_metadata('operator')}")

        # Get a single spectrum from the map
        single_spectrum = map_data1.get_spectrum_by_index(5)
        print(f"Extracted spectrum: {single_spectrum}")
        print(f"Extracted spectrum metadata: {single_spectrum.get_metadata()}")
        assert single_spectrum.wavelength.shape == map_data1.calibration.shape
        assert np.array_equal(single_spectrum.wavelength, map_data1.calibration)
        assert single_spectrum.get_metadata('x_pos') == map_data1.x_pos[5]

        # Test negative intensity clamping for MapData
        dc_neg = np.random.rand(3, 4)
        dc_neg[0, 1] = -5
        dc_neg[2, 3] = -0.1
        map_neg_test = MapData(dc_neg, np.arange(4), np.arange(3), np.arange(3), map_label="Map Negative Test")
        print(f"Original map intensity with negative values (first spectrum): {dc_neg[0,:]}")
        print(f"Clamped map intensity (first spectrum): {map_neg_test.data_cube[0,:]}")
        assert np.all(map_neg_test.data_cube >= 0)


    except (SparcnyxInvalidDataError, SparcnyxProcessingError) as e:
        print(f"Error creating MapData: {e.message}")
    except Exception as e:
        print(f"Unexpected error: {e}")

    # Invalid MapData (mismatched shapes)
    try:
        data_cube = np.random.rand(10, 50)
        calibration = np.linspace(200, 900, 49) # Mismatched
        x_positions = np.random.rand(10)
        y_positions = np.random.rand(10)
        MapData(data_cube, calibration, x_positions, y_positions, map_label="Invalid Map Cal")
    except SparcnyxInvalidDataError as e:
        print(f"\nCaught expected error (Invalid Map Cal): {e.message}")

    # Invalid MapData (empty data cube)
    try:
        MapData(np.array([]).reshape(0, 0), [], [], [], map_label="Empty Map")
    except SparcnyxInvalidDataError as e:
        print(f"Caught expected error (Empty Map): {e.message}")

    # Invalid index for get_spectrum_by_index
    try:
        map_data1.get_spectrum_by_index(map_data1.num_spectra) # Out of bounds
    except IndexError as e:
        print(f"Caught expected error (IndexError): {e}")

    print("\nSpectrum and Map data models are robustly defined.")