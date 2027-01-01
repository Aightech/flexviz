#!/usr/bin/env python3
"""Build the two release packages for KiCad's Plugin and Content Manager.

KiCad 11 removed the in-process (SWIG) plugin API and only loads IPC plugins,
while KiCad 7 and 8 know nothing about IPC. One archive with both would show
every button twice on KiCad 9 and 10, so each API gets its own version:

    classic   KiCad 7 to 10
    ipc       KiCad 11 and later

Usage:
    python scripts/build_packages.py [output folder, default: dist]

Writes the archives and metadata.json, which describes both of them for
KiCad's official plugin repository.
"""

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = "plugins/com_github_aightech_flexviz"
DOWNLOADS = "https://github.com/Aightech/flexviz/releases/download"

CLASSIC_ONLY = {"__init__.py", "plugin.py", "fold_placer.py", "swig_board.py"}
IPC_ONLY = {"plugin.json", "requirements.txt", "ipc_common.py", "ipc_create_fold.py",
            "ipc_open_viewer.py"}

PACKAGES = {
    "classic": {
        "version": {"version": "1.2.0", "status": "stable",
                    "kicad_version": "7.0", "kicad_version_max": "10.99"},
        "leave_out": IPC_ONLY,
    },
    "ipc": {
        "version": {"version": "1.3.0", "status": "testing", "runtime": "ipc",
                    "kicad_version": "11.0"},
        "leave_out": CLASSIC_ONLY - {"swig_board.py"},  # the viewer imports it
    },
}


def plugin_files(leave_out):
    """Files committed to git, so local logs and settings can never be shipped."""
    listed = subprocess.run(["git", "ls-files", PLUGIN], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.splitlines()
    names = [Path(path).relative_to(PLUGIN).as_posix() for path in listed]
    return [n for n in names if n not in leave_out and not n.endswith(".drawio.svg")]


def build(kind, output):
    """Write one package and return its entry for the plugin repository."""
    package = PACKAGES[kind]
    version = dict(package["version"])
    template = json.loads((ROOT / "metadata.template.json").read_text(encoding="utf-8"))
    path = output / f"flexviz-{version['version']}.zip"

    contents = {f"plugins/{name}": (ROOT / PLUGIN / name).read_bytes()
                for name in plugin_files(package["leave_out"])}
    contents["resources/icon.png"] = (ROOT / PLUGIN / "resources/icon.png").read_bytes()
    contents["metadata.json"] = json.dumps({**template, "versions": [version]}, indent=4).encode()

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(contents.items()):
            # A fixed date makes the same source always give the same checksum
            entry = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            entry.external_attr = 0o644 << 16
            archive.writestr(entry, data, zipfile.ZIP_DEFLATED)

    return {**version,
            "download_url": f"{DOWNLOADS}/v{version['version']}/{path.name}",
            "download_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "download_size": path.stat().st_size,
            "install_size": sum(len(data) for data in contents.values())}


def main():
    output = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "dist")
    output.mkdir(parents=True, exist_ok=True)
    template = json.loads((ROOT / "metadata.template.json").read_text(encoding="utf-8"))
    versions = [build(kind, output) for kind in ("ipc", "classic")]
    (output / "metadata.json").write_text(
        json.dumps({**template, "versions": versions}, indent=4) + "\n", encoding="utf-8")
    for entry in versions:
        print(f"{entry['version']}: {entry['download_size']} bytes, sha256 {entry['download_sha256']}")


if __name__ == "__main__":
    main()
