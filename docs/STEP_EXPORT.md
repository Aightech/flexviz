# STEP export

In the viewer, click **Export** and choose **STEP**. This works in every KiCad version without installing anything. The file contains the folded board as solid geometry, with true planes and cylinders rather than triangles.

Copper, pads and the simple component boxes are not exported. The 3D models of the components are, unless you untick them. Models that only exist as WRL are left out by default, because they become a mass of triangles. When a WRL model has a STEP file with the same name beside it, the STEP file is used. If its origin is elsewhere than that of the WRL model, it is moved to where the WRL model is, because the footprint was made for that one. This works when both have the same shape and direction.

## What makes the file large

The window that opens before the export has a bar for each model file, the heaviest first, with its share of the whole file. Select a line to see where the file is and which components use it. A STEP model is stored once however many components use it, so a large part that is used once weighs more than a small one that is used a hundred times. Entries that a model file repeats, such as the same point or direction written again for each use, are also stored once, so a model usually adds less than the size of its own file. The sizes are estimates, usually within a few percent. They are rougher for models that only exist as WRL.

To make the export smaller, replace the model of a heavy component with a simpler one. Models from EasyEDA often have a tiny logo engraved on them, which takes a few hundred kB in each file.

After the export, the viewer lists the models that are missing from the file and why.

**Models that are not found.** FlexViz looks where KiCad does: beside the board, in KiCad's own library, in the folders of your footprint libraries, and in the path variables set in KiCad. You can add folders with the `FLEXVIZ_3DMODEL_DIRS` environment variable.

## Two exporters

| Exporter | Needs | Result |
|---|---|---|
| Built-in | Nothing | One exact solid for the board, parts with their colours |
| OCP | `build123d` | One solid for the board, parts without colours, or as boxes with `--bbox-models` |

The viewer always uses the built-in exporter. The OCP exporter is for the command line. Do not install `build123d` into KiCad's own Python, as its libraries conflict with KiCad's.

## Command line

```bash
git clone https://github.com/Aightech/flexviz.git
cd flexviz
python3 -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements-optional.txt           # optional, enables the OCP exporter
python plugins/com_github_aightech_flexviz/step_export_cli.py board.kicad_pcb board.step
```

| Option | Meaning |
|---|---|
| `--backend native`, `ocp` or `auto` | Exporter to use (default `native`, the built-in one). `auto` takes OCP when it is installed |
| `--marker-layer LAYER` | Layer with the fold markers (default `User.1`) |
| `--stiffener-layer LAYER` | Layer with the stiffener outlines (default: none) |
| `--stiffener-thickness MM` | Stiffener thickness (default 0.2) |
| `--stiffener-side top` or `bottom` | Side the stiffener is on (default `bottom`) |
| `--include-models` | Include the components' 3D models |
| `--include-wrl-models` | Also include models that only exist as WRL |
| `--bbox-models` | Use boxes instead of full models (OCP only) |
| `--compress` | Write a compressed `.stpZ` file |

The command line does not read the settings saved by the viewer.

`build123d` 0.12, 0.14 and 0.15 are tested. If a later version changes its geometry kernel, `auto` falls back to the built-in exporter.

## How the built-in exporter works

1. `exact_outline.py` turns the outline and the holes into polygons with fine chords, and remembers the circles that the arcs belong to.
2. The board is cut into flat and bent regions at the bend lines, as for the 3D view (see [the maths](math/README.md)).
3. `exact_outline.py` then joins the chords of each region to true arcs again. Where a bend line cuts an arc, the corner moves from the chord to the arc.
4. `step_board.py` builds the solid. A flat region is a slab and a bent region is a piece of tube with radius `R` and `R + thickness`. `board_frame.py` says where each one is. Regions that touch share their edges and have no wall between them, so the board is one solid. An edge that runs diagonally over a bend, such as the rim of a hole, is a smooth curve, accurate to about a thousandth of a millimetre or better.
5. Stiffeners are flat slabs that move with the region at their centre.
6. `step_models.py` finds the model of each component and its position. `step_align.py` compares it with the WRL model that it stands in for. `step_embed.py` copies the model's file into the export once, with its units, colours and sub-assemblies, and each component is a placement of it.
7. `step_writer.py` writes the file. It mirrors the Y axis, which points down in KiCad and up in CAD programs.

A bend that is tighter than the board is thick has no valid solid. The export then stops and names the bend.
