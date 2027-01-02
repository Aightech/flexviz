# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

KiCad Flex Viewer is a KiCad Python plugin for visualizing folded/bent flex PCBs in 3D. It provides toolbar buttons in KiCad PCB Editor to create fold markers and view the bent PCB in an interactive 3D window.

## Commands

### Running Tests

```bash
# Activate virtual environment first
source venv/bin/activate

# Run all tests
pytest tests/ -v

# Run a single test file
pytest tests/test_kicad_parser.py -v

# Run with coverage
pytest tests/ --cov=. --cov-report=html
```

### Installation (Development)

```bash
./install.sh  # Creates symlink to KiCad plugins directory
```

### Dependencies

```bash
pip install -r requirements-dev.txt
```

### Building releases

```bash
python scripts/build_packages.py   # both ZIPs and metadata.json, into dist/
```

## Repository Structure

`plugins/com_github_aightech_flexviz/` holds one code base for two KiCad plugin systems:

| Files | Used by |
|---|---|
| `__init__.py`, `plugin.py`, `fold_placer.py` | Classic (SWIG) plugin, in-process, KiCad 7-10 |
| `plugin.json`, `requirements.txt`, `ipc_*.py` | IPC plugin, separate process, the only kind KiCad 11 loads |
| everything else | Both |

Other folders: `tests/`, `docs/` (user docs, and `docs/math/` with plots), `scripts/` (packaging, profiling), `.github/workflows/` (tests on all platforms).

Code must run on Python 3.9 (KiCad on macOS): no `X | None` in annotations. Modules import each other relatively first and fall back to absolute imports, because IPC scripts and tests run without the package.

## Architecture

### Data Flow Pipeline

```
.kicad_pcb file → KiCadPCB parser → BoardGeometry + FoldMarkers → FoldDefinitions → Mesh → OpenGL render
```

1. **kicad_parser.py**: S-expression tokenizer/parser that reads `.kicad_pcb` files into an `SExpr` tree structure. The `KiCadPCB` class wraps this with convenience methods.

   `board_shapes.py` turns every kind of Edge.Cuts shape into closed contours.

2. **geometry.py**: Extracts board geometry (outline, traces, pads, components) from parsed PCB data into a `BoardGeometry` dataclass.

   `planar_subdivision.py` cuts the board into `regions.py` regions at the bend lines, and `fold_recipes.py` decides which folds move each region.

3. **markers.py**: Detects fold markers from a configurable User layer (default: User.1). Uses dimension-first detection: starts from each dimension's start point and finds the containing parallel line pair. This avoids mismatch when markers are close together. Fold axis direction is normalized for consistency (horizontal folds: +X, vertical folds: +Y) to ensure parallel folds have consistent perpendicular directions.

4. **bend_transform.py**: Transforms single 2D points into 3D with the region's fold_recipe, which says which folds affect it and how (IN_ZONE or AFTER). STEP export uses this. It must work without numpy.

5. **folding.py**: The same maths for the viewer, for whole regions at once. Regions with the same recipe form a group with one 4x4 matrix, and a group in a bend also has a curvature. `Folding.update()` recomputes only those when an angle changes. `docs/DISPLAY_SPEED.md` explains why.

   `layers.py` builds the board, traces, pads, component boxes and stiffeners as `FlatMesh` objects (`flat_mesh.py`), whose corners are stored unfolded, in the coordinates of their group. Never put folded positions in a layer: they would have to be built again for each angle.

   `model_layer.py` places the 3D models, each shape stored once. `kicad_models.py` reads KiCad's model cache and has `kicad-cli` fill it, and `model_loader.py` is the fallback. `polygon_ops.py` and `triangulation.py` hold the 2D geometry.

6. **viewer.py**: viewer window (`FlexViewerFrame`). It builds the layers in a thread and shows each one when it is ready. `viewer_panel.py` builds its controls, `angle_row.py` is the control for one fold or one named angle, and `viewer_export.py` holds the export buttons. `gl_canvas.py` holds the camera and the layers, and `gl_layers.py` draws them with OpenGL 1.5. The viewer needs PyOpenGL and numpy.

7. **plugin.py** / **ipc_create_fold.py**, **ipc_open_viewer.py**: Entry points of the two plugins. `swig_board.py` and `ipc_common.py` read the open board without saving it, and write changed angles to it. `save_angles.py` decides which texts to change. KiCad only notices changes made while a plugin button runs, so `swig_board.change_open_board` presses the viewer's button again.

8. **step_export.py**: Built-in STEP export (pure Python, no numpy). `exact_outline.py` finds the lines and true arcs around each region, `board_frame.py` gives the plane or cylinder of each region, and `step_board.py` joins them to one solid. `step_models.py` places the component models and `step_align.py` moves a STEP model to where the footprint's WRL model is, and `step_embed.py` copies their files. `step_writer.py` writes the file. Coordinates are KiCad's (Y down) everywhere; only `StepWriter(mirror_y=True)` turns them into CAD's.

   `step_options.py` is the window before the export. Its bars come from `step_weight.py`, which estimates what each model adds to the file.

   Models are found by `model_loader.expand_kicad_vars`, which uses `kicad_settings.py` to read KiCad's library tables and path variables.

   Tests read STEP files back with `tests/step_file.py` (closed solids, true circles, placed parts), and with Open CASCADE in `tests/test_step_native_occ.py` when `build123d` is installed.

   `step_export_ocp.py` is an optional exporter based on build123d; `outline_arcs.py` and `step_regions.py` prepare its regions, `ocp_shapes.py` makes its faces and solids, `ocp_shell.py` sews them into one. They take every OpenCASCADE name from `ocp_compat.py`, which hides the differences between build123d versions.

   Scripts in other projects import `_compute_component_placement` from `step_export` and `split_board_into_regions` from `planar_subdivision`: keep those names working.

### KiCad Plugin Entry Point

`plugins/com_github_aightech_flexviz/__init__.py` registers the action plugins. If imports fail, it logs errors to `flex_viewer_error.log` and registers a dummy error-reporting plugin instead.

### Fold Marker Convention

Fold markers on a User layer (configurable via viewer or config) consist of:
- Two parallel dotted lines defining the bend zone boundaries
- A dimension object between them showing the bend angle (positive = toward viewer)
- Bend radius is derived from: `R = line_distance / angle_in_radians`
- Marker detection uses dimension-first approach: finds the dimension start point, then locates containing parallel lines

### Configuration

`config.py` manages user preferences via `FlexConfig` class:
- `marker_layer`: Layer for fold markers (default: "User.1")
- `bend_subdivisions`: Number of subdivisions in bend zones
- `stiffener_layer_top/bottom`: Layers for stiffener regions
- `stiffener_thickness`: Thickness of stiffeners in mm
- Settings are saved per-PCB in `<pcb_name>.flex_config.json`

### Test Data

Test fixtures in `tests/conftest.py` provide paths to test PCB files in `tests/test_data/`. The `minimal_pcb_content` fixture provides inline S-expression content for simple tests.
