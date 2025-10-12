import unittest
import os
import shutil
import uuid
import json
from datetime import datetime
import numpy as np
from unittest.mock import patch, MagicMock

# Assuming sparcnyx is installed or its root is in the Python path
from core.project_model import Project, ProjectDataEncoder
from core.spectrum_data import SpectrumData, MapData
from core.errors import SparcnyxFileError, SparcnyxDataError
from config import APP_NAME, APP_VERSION

class TestProjectModel(unittest.TestCase):

    def setUp(self):
        """
        Set up a temporary directory for testing project files and
        initialize common test data.
        """
        self.test_dir = os.path.join(os.getcwd(), "temp_sparcnyx_test_dir")
        os.makedirs(self.test_dir, exist_ok=True)
        self.default_project_name = "Test Project"
        self.project_filepath = os.path.join(self.test_dir, f"{self.default_project_name}.{Project._PROJECT_FILE_EXTENSION}")
        self.project_base_dir = os.path.join(self.test_dir, self.default_project_name.replace(" ", "_"))

        # Initialize mock data for SpectrumData and MapData
        self.wavelength_1d = np.linspace(200, 800, 1000)
        self.intensity_1d = np.random.rand(1000) * 100 + 50
        self.spectrum1_label = "Test Spectrum 1"
        self.spectrum2_label = "Test Spectrum 2"

        self.data_cube_2d = np.random.rand(50, 1000) * 100 + 50 # 50 spectra, 1000 wavelength points
        self.calibration_2d = np.linspace(200, 800, 1000)
        self.x_pos_2d = np.arange(50) % 5
        self.y_pos_2d = np.arange(50) // 5
        self.map1_label = "Test Map 1"

    def tearDown(self):
        """
        Clean up the temporary directory after each test.
        """
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_project_initialization(self):
        """
        Test the successful initialization of a new Project object.
        """
        project = Project(self.default_project_name, self.test_dir)

        self.assertIsInstance(project.uid, uuid.UUID)
        self.assertEqual(project.name, self.default_project_name)
        self.assertIsInstance(project.created_at, datetime)
        self.assertIsNone(project.last_saved_at)
        self.assertEqual(project.project_base_dir, self.project_base_dir)
        self.assertEqual(project._manifest_filepath, os.path.join(self.project_base_dir, Project._MANIFEST_FILENAME))
        self.assertEqual(project._data_storage_dir, os.path.join(self.project_base_dir, Project._DATA_STORAGE_DIR_NAME))
        self.assertTrue(os.path.exists(self.project_base_dir))
        self.assertTrue(os.path.exists(project._data_storage_dir))
        self.assertIn("Sparcnyx Version", project.project_metadata)
        self.assertEqual(project.project_metadata["Sparcnyx Version"], APP_VERSION)

    def test_project_initialization_existing_dir_raises_error(self):
        """
        Test that initializing a project in an existing non-empty directory
        without explicit overwrite raises an error.
        """
        os.makedirs(self.project_base_dir, exist_ok=True)
        with open(os.path.join(self.project_base_dir, "some_file.txt"), "w") as f:
            f.write("content")

        with self.assertRaisesRegex(SparcnyxFileError, "Project directory already exists"):
            Project(self.default_project_name, self.test_dir)
        
        # Test with overwrite
        project = Project(self.default_project_name, self.test_dir, overwrite_existing=True)
        self.assertTrue(os.path.exists(project.project_base_dir))
        self.assertFalse(os.path.exists(os.path.join(self.project_base_dir, "some_file.txt")))


    def test_add_spectrum_to_project(self):
        """
        Test adding a SpectrumData object to the project.
        """
        project = Project(self.default_project_name, self.test_dir)
        spectrum = SpectrumData(self.wavelength_1d, self.intensity_1d, label=self.spectrum1_label)
        project.add_spectrum(spectrum)

        self.assertIn(str(spectrum.uid), project.spectra)
        self.assertEqual(project.spectra[str(spectrum.uid)], spectrum)
        self.assertIsInstance(project.last_saved_at, datetime) # Should mark as modified

    def test_add_map_data_to_project(self):
        """
        Test adding a MapData object to the project.
        """
        project = Project(self.default_project_name, self.test_dir)
        map_data = MapData(self.data_cube_2d, self.calibration_2d, self.x_pos_2d, self.y_pos_2d, map_label=self.map1_label)
        project.add_map(map_data)

        self.assertIn(str(map_data.uid), project.maps)
        self.assertEqual(project.maps[str(map_data.uid)], map_data)
        self.assertIsInstance(project.last_saved_at, datetime) # Should mark as modified

    def test_get_spectrum_by_uid(self):
        """
        Test retrieving a SpectrumData object by its UID.
        """
        project = Project(self.default_project_name, self.test_dir)
        spectrum = SpectrumData(self.wavelength_1d, self.intensity_1d, label=self.spectrum1_label)
        project.add_spectrum(spectrum)

        retrieved_spectrum = project.get_spectrum(str(spectrum.uid))
        self.assertEqual(retrieved_spectrum, spectrum)

        self.assertIsNone(project.get_spectrum(str(uuid.uuid4()))) # Non-existent UID

    def test_get_map_by_uid(self):
        """
        Test retrieving a MapData object by its UID.
        """
        project = Project(self.default_project_name, self.test_dir)
        map_data = MapData(self.data_cube_2d, self.calibration_2d, self.x_pos_2d, self.y_pos_2d, map_label=self.map1_label)
        project.add_map(map_data)

        retrieved_map = project.get_map(str(map_data.uid))
        self.assertEqual(retrieved_map, map_data)

        self.assertIsNone(project.get_map(str(uuid.uuid4()))) # Non-existent UID

    def test_remove_spectrum_from_project(self):
        """
        Test removing a SpectrumData object from the project.
        """
        project = Project(self.default_project_name, self.test_dir)
        spectrum = SpectrumData(self.wavelength_1d, self.intensity_1d, label=self.spectrum1_label)
        project.add_spectrum(spectrum)

        self.assertTrue(project.remove_spectrum(str(spectrum.uid)))
        self.assertNotIn(str(spectrum.uid), project.spectra)
        self.assertIsInstance(project.last_saved_at, datetime) # Should mark as modified

        self.assertFalse(project.remove_spectrum(str(uuid.uuid4()))) # Try to remove non-existent

    def test_remove_map_from_project(self):
        """
        Test removing a MapData object from the project.
        """
        project = Project(self.default_project_name, self.test_dir)
        map_data = MapData(self.data_cube_2d, self.calibration_2d, self.x_pos_2d, self.y_pos_2d, map_label=self.map1_label)
        project.add_map(map_data)

        self.assertTrue(project.remove_map(str(map_data.uid)))
        self.assertNotIn(str(map_data.uid), project.maps)
        self.assertIsInstance(project.last_saved_at, datetime) # Should mark as modified

        self.assertFalse(project.remove_map(str(uuid.uuid4()))) # Try to remove non-existent

    @patch('sparcnyx.core.project_model.pickle')
    @patch('sparcnyx.core.project_model.json')
    def test_save_project_structure_and_serialization(self, mock_json, mock_pickle):
        """
        Test the project save mechanism, ensuring manifest and binary data
        are handled correctly without actually writing.
        """
        project = Project(self.default_project_name, self.test_dir)
        spectrum = SpectrumData(self.wavelength_1d, self.intensity_1d, label=self.spectrum1_label)
        map_data = MapData(self.data_cube_2d, self.calibration_2d, self.x_pos_2d, self.y_pos_2d, map_label=self.map1_label)
        project.add_spectrum(spectrum)
        project.add_map(map_data)

        # Mock the actual file operations
        mock_open = MagicMock()
        with patch('builtins.open', mock_open):
            project.save()

        # Verify JSON dump call for manifest
        mock_json.dump.assert_called_once()
        manifest_data = mock_json.dump.call_args[0][0]
        self.assertEqual(manifest_data["name"], self.default_project_name)
        self.assertIn(str(spectrum.uid), manifest_data["spectra"])
        self.assertIn(str(map_data.uid), manifest_data["maps"])

        # Verify pickle dump calls for binary data
        self.assertEqual(mock_pickle.dump.call_count, 2)
        # Check that spectrum and map were passed to pickle.dump
        pickled_objects = [call.args[0] for call in mock_pickle.dump.call_args_list]
        self.assertIn(spectrum, pickled_objects)
        self.assertIn(map_data, pickled_objects)

        self.assertTrue(project.last_saved_at is not None)
        # Ensure project_base_dir exists
        self.assertTrue(os.path.exists(project.project_base_dir))
        self.assertTrue(os.path.exists(project._data_storage_dir))


    def test_save_and_load_empty_project(self):
        """
        Test saving and loading an empty project.
        """
        project = Project(self.default_project_name, self.test_dir)
        project.save()

        # Simulate clearing the current project state
        Project._current_project = None

        loaded_project = Project.load(self.project_base_dir)

        self.assertEqual(loaded_project.name, self.default_project_name)
        self.assertIsInstance(loaded_project.uid, uuid.UUID)
        self.assertTrue(loaded_project.spectra == {})
        self.assertTrue(loaded_project.maps == {})
        self.assertTrue(loaded_project.last_saved_at is not None)
        self.assertNotEqual(loaded_project.created_at, loaded_project.last_saved_at)


    def test_save_and_load_project_with_data(self):
        """
        Test saving and loading a project with SpectrumData and MapData.
        This tests the full hybrid serialization/deserialization.
        """
        original_project = Project(self.default_project_name, self.test_dir)
        spectrum = SpectrumData(self.wavelength_1d, self.intensity_1d, label=self.spectrum1_label,
                                metadata={"original_file": "spec1.txt"})
        map_data = MapData(self.data_cube_2d, self.calibration_2d, self.x_pos_2d, self.y_pos_2d,
                           map_label=self.map1_label, global_metadata={"scan_area": "10x10"})
        original_project.add_spectrum(spectrum)
        original_project.add_map(map_data)
        original_project.save()

        # Simulate clearing the current project state
        Project._current_project = None

        loaded_project = Project.load(self.project_base_dir)

        self.assertEqual(original_project.uid, loaded_project.uid)
        self.assertEqual(original_project.name, loaded_project.name)
        self.assertEqual(len(original_project.spectra), len(loaded_project.spectra))
        self.assertEqual(len(original_project.maps), len(loaded_project.maps))

        # Verify spectrum data integrity
        loaded_spectrum = loaded_project.get_spectrum(str(spectrum.uid))
        self.assertIsNotNone(loaded_spectrum)
        self.assertEqual(loaded_spectrum.uid, spectrum.uid)
        self.assertEqual(loaded_spectrum.label, spectrum.label)
        np.testing.assert_array_equal(loaded_spectrum.wavelength, spectrum.wavelength)
        np.testing.assert_array_equal(loaded_spectrum.intensity, spectrum.intensity)
        self.assertEqual(loaded_spectrum.get_metadata("original_file"), "spec1.txt")

        # Verify map data integrity
        loaded_map_data = loaded_project.get_map(str(map_data.uid))
        self.assertIsNotNone(loaded_map_data)
        self.assertEqual(loaded_map_data.uid, map_data.uid)
        self.assertEqual(loaded_map_data.map_label, map_data.map_label)
        np.testing.assert_array_equal(loaded_map_data.data_cube, map_data.data_cube)
        np.testing.assert_array_equal(loaded_map_data.calibration, map_data.calibration)
        np.testing.assert_array_equal(loaded_map_data.x_pos, map_data.x_pos)
        np.testing.assert_array_equal(loaded_map_data.y_pos, map_data.y_pos)
        self.assertEqual(loaded_map_data.get_global_metadata("scan_area"), "10x10")

        # Verify that loaded objects are new instances, not references to original
        self.assertIsNot(loaded_spectrum, spectrum)
        self.assertIsNot(loaded_map_data, map_data)

    def test_load_non_existent_project(self):
        """
        Test loading a project from a non-existent path.
        """
        non_existent_path = os.path.join(self.test_dir, "non_existent_proj")
        with self.assertRaisesRegex(SparcnyxFileError, "Project directory or manifest not found"):
            Project.load(non_existent_path)

    def test_load_invalid_project_structure(self):
        """
        Test loading a project from a directory missing key files.
        """
        os.makedirs(self.project_base_dir) # Create dir but no manifest
        with self.assertRaisesRegex(SparcnyxFileError, "Project directory or manifest not found"):
            Project.load(self.project_base_dir)

        # Create manifest but no data storage dir
        manifest_filepath = os.path.join(self.project_base_dir, Project._MANIFEST_FILENAME)
        with open(manifest_filepath, 'w') as f:
            json.dump({"name": "Invalid", "uid": str(uuid.uuid4()), "spectra": {}}, f)
        with self.assertRaisesRegex(SparcnyxFileError, "Data storage directory not found"):
            Project.load(self.project_base_dir)

    def test_project_data_encoder_json_serialization(self):
        """
        Test the custom JSON encoder for datetime and UUID objects.
        """
        test_uuid = uuid.uuid4()
        test_datetime = datetime.now()
        test_data = {
            "id": test_uuid,
            "timestamp": test_datetime,
            "nested": {
                "sub_id": uuid.uuid4()
            }
        }
        
        encoded_json = json.dumps(test_data, cls=ProjectDataEncoder)
        decoded_data = json.loads(encoded_json)

        self.assertEqual(decoded_data["id"], str(test_uuid))
        self.assertEqual(decoded_data["timestamp"], test_datetime.isoformat())
        self.assertEqual(decoded_data["nested"]["sub_id"], str(test_data["nested"]["sub_id"]))

    def test_project_data_encoder_spectrum_map_serialization_references_only(self):
        """
        Ensure ProjectDataEncoder only serializes UIDs for SpectrumData/MapData,
        not the full objects, to keep manifest light.
        """
        spectrum = SpectrumData(self.wavelength_1d, self.intensity_1d, label=self.spectrum1_label)
        map_data = MapData(self.data_cube_2d, self.calibration_2d, self.x_pos_2d, self.y_pos_2d, map_label=self.map1_label)

        test_data = {
            "spectrum_ref": spectrum,
            "map_ref": map_data,
            "other_data": "value"
        }

        encoded_json = json.dumps(test_data, cls=ProjectDataEncoder)
        decoded_data = json.loads(encoded_json)

        self.assertEqual(decoded_data["spectrum_ref"], str(spectrum.uid))
        self.assertEqual(decoded_data["map_ref"], str(map_data.uid))
        self.assertEqual(decoded_data["other_data"], "value")

    def test_current_project_management(self):
        """
        Test the singleton-like behavior of Project._current_project.
        """
        project1 = Project(self.default_project_name + "1", self.test_dir)
        self.assertEqual(Project.get_current_project(), project1)

        project2 = Project(self.default_project_name + "2", self.test_dir, overwrite_existing=True)
        self.assertEqual(Project.get_current_project(), project2) # New project replaces old

        # Load should also set current project
        project2.save()
        Project._current_project = None # Clear for load test
        loaded_project = Project.load(project2.project_base_dir)
        self.assertEqual(Project.get_current_project(), loaded_project)
        self.assertEqual(loaded_project.uid, project2.uid)

    def test_mark_as_modified(self):
        """
        Test the mark_as_modified method correctly updates last_saved_at.
        """
        project = Project(self.default_project_name, self.test_dir)
        initial_save_time = project.last_saved_at
        self.assertIsNone(initial_save_time) # Should be None initially

        project.mark_as_modified()
        self.assertIsInstance(project.last_saved_at, datetime)
        first_modified_time = project.last_saved_at

        # Simulate some time passing
        import time
        time.sleep(0.01) # Ensure a different timestamp

        project.mark_as_modified()
        second_modified_time = project.last_saved_at
        self.assertGreater(second_modified_time, first_modified_time)

    def test_string_representation(self):
        """
        Test __str__ and __repr__ methods.
        """
        project = Project(self.default_project_name, self.test_dir)
        
        # Test __str__
        str_repr = str(project)
        self.assertIn(self.default_project_name, str_repr)
        self.assertIn(str(project.uid), str_repr)
        self.assertIn(f"Spectra: {len(project.spectra)}", str_repr)
        self.assertIn(f"Maps: {len(project.maps)}", str_repr)

        # Test __repr__
        repr_repr = repr(project)
        self.assertIn("Project(", repr_repr)
        self.assertIn(f"name='{self.default_project_name}'", repr_repr)
        self.assertIn(f"uid='{project.uid}'", repr_repr)
        self.assertIn(f"project_base_dir='{project.project_base_dir}'", repr_repr)


if __name__ == '__main__':
    unittest.main(argv=['first-arg-is-ignored'], exit=False)