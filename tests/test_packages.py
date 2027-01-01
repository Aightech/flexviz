"""The release archives contain what each KiCad version needs, and nothing private."""

import ast
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "build_packages.py"

if not shutil.which("git") or not (ROOT / ".git").exists():
    pytest.skip("packages are built from a git checkout", allow_module_level=True)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    output = tmp_path_factory.mktemp("dist")
    subprocess.run([sys.executable, str(SCRIPT), str(output)], check=True)
    return output


@pytest.fixture(params=["1.2.0", "1.3.0"])
def archive(built, request):
    with zipfile.ZipFile(built / f"flexviz-{request.param}.zip") as opened:
        yield opened


def test_entry_points_match_the_kicad_version(built):
    def names(version):
        return set(zipfile.ZipFile(built / f"flexviz-{version}.zip").namelist())

    assert "plugins/__init__.py" in names("1.2.0")
    assert "plugins/plugin.json" not in names("1.2.0")
    assert {"plugins/plugin.json", "plugins/requirements.txt"} <= names("1.3.0")
    assert "plugins/__init__.py" not in names("1.3.0")


def test_every_local_import_is_included(archive):
    included = {Path(n).stem for n in archive.namelist() if n.endswith(".py")}
    local = {p.stem for p in (ROOT / "plugins/com_github_aightech_flexviz").glob("*.py")}
    for name in archive.namelist():
        if name.endswith(".py"):
            for node in ast.walk(ast.parse(archive.read(name))):
                if isinstance(node, ast.ImportFrom) and node.module in local:
                    assert node.module in included, f"{name} imports {node.module}"


def test_only_expected_kinds_of_file_are_shipped(archive):
    assert {Path(n).suffix for n in archive.namelist()} <= {".py", ".png", ".json", ".txt"}
    assert not [n for n in archive.namelist() if "flex_config" in n]


def test_metadata_describes_exactly_this_version(archive):
    metadata = json.loads(archive.read("metadata.json"))
    version, = metadata["versions"]
    assert version["version"] in archive.filename
    assert "download_url" not in version  # KiCad rejects it inside the archive


def test_repository_metadata_matches_the_archives(built):
    for version in json.loads((built / "metadata.json").read_text())["versions"]:
        archive = built / Path(version["download_url"]).name
        assert archive.stat().st_size == version["download_size"]


def test_plugin_version_matches_the_classic_package(built):
    source = (ROOT / "plugins/com_github_aightech_flexviz/__init__.py").read_text()
    assert '__version__ = "1.2.0"' in source
