"""Finding a component's 3D model file."""

from pathlib import Path

import pytest

import model_loader
from model_loader import expand_kicad_vars


@pytest.fixture
def library(tmp_path, monkeypatch):
    """A stand-in for KiCad's installed model library."""
    model = tmp_path / "lib" / "R.3dshapes" / "R_0201.step"
    model.parent.mkdir(parents=True)
    model.touch()
    for version in range(6, 13):
        monkeypatch.delenv(f"KICAD{version}_3DMODEL_DIR", raising=False)
    return model


@pytest.mark.parametrize("version", [7, 10, 11])
def test_any_kicad_version_uses_the_installed_library(library, monkeypatch, version):
    monkeypatch.setattr(model_loader, "installed_model_dirs", lambda v: [str(library.parent.parent)])
    path = "${KICAD%d_3DMODEL_DIR}/R.3dshapes/R_0201.step" % version
    assert Path(expand_kicad_vars(path)) == library


def test_kicad_11_and_macos_locations_are_known():
    folders = model_loader.installed_model_dirs("11")
    assert "C:/Program Files/KiCad/11.0/share/kicad/3dmodels" in folders
    assert "/Applications/KiCad/KiCad.app/Contents/SharedSupport/3dmodels" in folders


def test_project_folder_variable(library):
    project = library.parent.parent
    assert Path(expand_kicad_vars("${KIPRJMOD}/R.3dshapes/R_0201.step", pcb_dir=str(project))) == library


def test_relative_path_falls_back_to_the_users_model_folders(library, tmp_path, monkeypatch):
    monkeypatch.setenv("FLEXVIZ_3DMODEL_DIRS", str(library.parent.parent))
    found = expand_kicad_vars("../R.3dshapes/R_0201.step", pcb_dir=str(tmp_path / "elsewhere"))
    assert Path(found) == library


def test_missing_model_is_none(library):
    assert expand_kicad_vars("${KICAD10_3DMODEL_DIR}/nope.step") is None
