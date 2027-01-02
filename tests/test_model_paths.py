"""Finding a component's 3D model file."""

from pathlib import Path

import json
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


# -- KiCad's own settings ------------------------------------------------------------------

@pytest.fixture
def settings(tmp_path, monkeypatch):
    """An empty settings folder of KiCad."""
    folder = tmp_path / "settings"
    (folder / "10.0").mkdir(parents=True)
    monkeypatch.setenv("KICAD_CONFIG_HOME", str(folder))
    return folder / "10.0"


@pytest.fixture
def parts_library(tmp_path):
    """A footprint library with its models beside it."""
    (tmp_path / "libs" / "parts.pretty").mkdir(parents=True)
    model = tmp_path / "libs" / "parts.3dshapes" / "D0402.step"
    model.parent.mkdir()
    model.write_text("")
    return model


def library_table(uri, kind="KiCad"):
    return f'(fp_lib_table\n  (version 7)\n  (lib (name "parts") (type "{kind}") (uri "{uri}") (options "") (descr "")))'


def find(path="../parts.3dshapes/D0402.step", folder=None):
    found = expand_kicad_vars(path, pcb_dir=folder and str(folder))
    return found and Path(found).resolve()


def test_relative_path_starts_at_the_footprint_library(tmp_path, settings, parts_library):
    """KiCad looks there, not only beside the board."""
    assert find(folder=tmp_path) is None
    (settings / "fp-lib-table").write_text(library_table((tmp_path / "libs" / "parts.pretty").as_posix()))
    assert find(folder=tmp_path) == parts_library.resolve()


def test_library_of_the_project(tmp_path, settings, parts_library):
    (tmp_path / "fp-lib-table").write_text(library_table("${KIPRJMOD}/libs/parts.pretty"))
    assert find(folder=tmp_path) == parts_library.resolve()


def test_library_in_a_table_inside_a_table(tmp_path, settings, parts_library):
    (tmp_path / "more").write_text(library_table((tmp_path / "libs" / "parts.pretty").as_posix()))
    (settings / "fp-lib-table").write_text(library_table((tmp_path / "more").as_posix(), "Table"))
    assert find() == parts_library.resolve()


def test_path_variable_from_the_settings_of_kicad(tmp_path, settings, parts_library):
    (settings / "kicad_common.json").write_text(
        json.dumps({"environment": {"vars": {"MY_LIBS": (tmp_path / "libs").as_posix()}}}))
    assert find("${MY_LIBS}/parts.3dshapes/D0402.step") == parts_library.resolve()
    (settings / "fp-lib-table").write_text(library_table("${MY_LIBS}/parts.pretty"))
    assert find() == parts_library.resolve()


@pytest.mark.parametrize("text", ["", "{}", '{"environment": {"vars": null}}', '{"environment": null}', "broken"])
def test_unusable_settings_are_ignored(settings, text):
    (settings / "kicad_common.json").write_text(text)
    (settings / "fp-lib-table").write_text(text)
    assert find("${MY_LIBS}/x.step") is None and find() is None
