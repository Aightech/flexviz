"""Reads where KiCad's settings say that libraries are."""

import glob
import json
import os
import re
import sys
from functools import lru_cache
from typing import Optional

_LIBRARY = re.compile(r'\(lib\s*\(name\s+(?:"[^"]*"|[^\s()]+)\)\s*\(type\s+"?(\w+)"?\)\s*\(uri\s+(?:"([^"]*)"|([^\s()]+))\)')


def settings_folders() -> list:
    """Settings folders of the installed KiCad versions, newest first."""
    if os.environ.get("KICAD_CONFIG_HOME"):
        base = os.environ["KICAD_CONFIG_HOME"]
    elif sys.platform == "win32":
        base = os.path.join(os.environ.get("APPDATA") or os.path.expanduser("~"), "kicad")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Preferences/kicad")
    else:
        base = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "kicad")

    def version(folder):
        return [int(n) for n in re.findall(r"\d+", os.path.basename(folder))]
    return sorted(filter(version, glob.glob(os.path.join(glob.escape(base), "*.*"))), key=version, reverse=True)


def path_variable(name: str, pcb_dir: Optional[str] = None) -> list:
    """Folders that a path variable such as KIPRJMOD stands for, best first."""
    values = [os.environ.get(name), pcb_dir if name == "KIPRJMOD" else None]
    for folder in settings_folders():
        values.append(_read(os.path.join(folder, "kicad_common.json"), _variables).get(name))
    return [v for v in values if v and isinstance(v, str)]


def footprint_libraries(pcb_dir: Optional[str] = None) -> list:
    """Folders of all footprint libraries, those of the project first."""
    tables = [os.path.join(folder, "fp-lib-table") for folder in [pcb_dir, *settings_folders()] if folder]
    libraries: dict = {}
    for table in tables:  # grows while tables inside tables are found
        for kind, quoted, plain in _read(table, _LIBRARY.findall):
            for path in _expand(quoted or plain, pcb_dir):
                if kind != "Table":
                    libraries[path] = None
                elif path not in tables:
                    tables.append(path)
    return list(libraries)


def _expand(path: str, pcb_dir) -> list:
    variable = re.search(r"\$\{([^}]+)\}", path)
    if not variable:
        return [path]
    return [path.replace(variable.group(0), value) for value in path_variable(variable.group(1), pcb_dir)]


def _variables(text: str) -> dict:
    """Path variables in the text of kicad_common.json."""
    try:
        return dict(json.loads(text)["environment"]["vars"])
    except (ValueError, KeyError, TypeError):
        return {}  # no such file, or no variables


def _read(path: str, parse):
    """Contents of a file, or of an empty text without it. Read again only when the file changes."""
    try:
        state = os.stat(path)
        return _read_once(path, parse, state.st_mtime_ns, state.st_size)
    except OSError:
        return parse("")


@lru_cache(maxsize=64)
def _read_once(path, parse, _changed, _size):
    with open(path, encoding="utf-8", errors="replace") as file:
        return parse(file.read())
