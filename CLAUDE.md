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

4. **bend_transform.py**: Transforms 2D flat geometry into 3D bent geometry using recipe-based fold application. Each region has a fold_recipe specifying which folds affect it and how (IN_ZONE or AFTER).

5. **mesh.py**: Builds each display layer. `board_mesh.py` and `trace_mesh.py` split their work into an angle-independent part and a fast transform, so changing an angle does not triangulate again. `component_mesh.py` (pads, component boxes, 3D models) and `stiffener_mesh.py` make the other layers. `polygon_ops.py` and `triangulation.py` hold the 2D geometry.

6. **viewer.py**: viewer window (`FlexViewerFrame`). `viewer_panel.py` builds its controls, `viewer_export.py` holds the export buttons and `gl_canvas.py` does the OpenGL drawing. Uses `wx.glcanvas` for rendering - no external 3D libraries needed since these are bundled with KiCad.

7. **plugin.py** / **ipc_create_fold.py**, **ipc_open_viewer.py**: Entry points of the two plugins. `swig_board.py` and `ipc_common.py` read the open board without saving it.

8. **step_export.py**: Built-in STEP export (pure Python). `outline_arcs.py` finds the outline's arcs again on each region, `step_regions.py` makes a solid of each region and `step_models.py` places the component models. `step_writer.py` writes the file, with `step_solids.py` and `step_embed.py` as parts of its `StepWriter` class.

   `step_export_ocp.py` is an optional exporter based on build123d; `ocp_shapes.py` makes its faces and solids, `ocp_shell.py` sews them into one. They take every OpenCASCADE name from `ocp_compat.py`, which hides the differences between build123d versions.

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
