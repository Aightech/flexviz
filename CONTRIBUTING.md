# Contributing

## Set up

```bash
git clone https://github.com/Aightech/flexviz.git
cd flexviz
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
pytest tests
```

`./install.sh` links the plugin into KiCad on Linux, so your changes are used after restarting KiCad.

The code must run on Python 3.9, which KiCad ships on macOS. Write `Optional[X]`, not `X | None`.

## Tests

`pytest tests` needs no KiCad. Some tests only run where their requirement is present:

| Tests | Need |
|---|---|
| `test_viewer_window.py` | wxPython, PyOpenGL, numpy, a display, and `FLEXVIZ_GUI_TESTS=1` |
| Parts of `test_kicad_models.py` | `kicad-cli` from KiCad 9 or later, and KiCad's 3D library |
| `test_pcbnew_plugin.py` | KiCad 7 to 10's Python |
| `test_ipc_plugin.py` | KiCad 11's `kicad-cli`, `kicad-python` and wxPython |
| `test_step_export_ocp.py` | `pip install -r requirements-optional.txt` |

GitHub runs all of them on every pull request, on Linux, Windows and macOS. Please add a test that fails without your fix.

## Two plugins, one code base

KiCad 7 to 10 loads `__init__.py` inside the editor (the "classic" or SWIG plugin). KiCad 11 only starts the scripts named in `plugin.json` as separate programs (the IPC plugin). Everything else is shared. [CLAUDE.md](CLAUDE.md) describes the modules.

## Release

1. Set the versions in `scripts/build_packages.py` and `__init__.py`, and update `CHANGELOG.md`.
2. Run `python scripts/build_packages.py`. It writes both ZIPs and `metadata.json` to `dist/`.
3. Publish one GitHub release per ZIP, tagged `v<version>`.
4. Send `dist/metadata.json` to KiCad's [plugin repository](https://gitlab.com/kicad/addons/metadata).

## Report a bug

Include your KiCad version, operating system, the steps, and any error text. On KiCad 7 to 10, startup errors are in `flex_viewer_error.log` in the plugin's folder.

Contributions are licensed under the MIT License.
