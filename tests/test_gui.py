"""Opens the window and every tab without a screen."""

import importlib
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("pytestqt")

from PyQt5.QtWidgets import QFileDialog, QMessageBox


@pytest.mark.parametrize("module,name", [
    ("data_input_tab", "DataInputTab"), ("preprocessing_tab", "PreprocessingTab"),
    ("peak_finding_tab", "PeakFindingTab"), ("peak_fitting_tab", "PeakFittingTab"),
    ("database_tab", "DatabaseTab"), ("chemometrics_tab", "ChemometricsTab")])
def test_tab_opens(qtbot, module, name):
    qtbot.addWidget(getattr(importlib.import_module(f"gui.tabs.{module}"), name)())


def test_new_save_and_reopen_project_from_the_menu(qtbot, monkeypatch, tmp_path):
    import sparcnyx_app
    from PyQt5.QtWidgets import QApplication
    monkeypatch.setattr(sparcnyx_app, "QApplication", lambda argv: QApplication.instance())
    controller = sparcnyx_app.SparcnyxApplication([])
    window = controller._main_window
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: pytest.fail(str(a[2])))
    monkeypatch.setattr(QMessageBox, "about", lambda *a: None)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "demo.sparcnyx-proj"), ""))
    window.new_project_action.trigger()
    assert controller._current_project.name == "demo"
    window.save_project_action.trigger()
    assert (tmp_path / "demo" / "project_manifest.json").exists()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path / "demo"))
    controller._current_project = None
    window.open_project_action.trigger()
    assert controller._current_project.name == "demo"
    window.about_action.trigger()
