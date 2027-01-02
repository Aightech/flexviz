# STEP export

In the viewer, click **Export** and choose **STEP**. This works in every KiCad version without installing anything. The file contains the folded board as solid geometry, with true planes and cylinders rather than triangles.

Copper, pads and the simple component boxes are not exported. You can choose to include the 3D models of the components.

## Two exporters

| Exporter | Needs | Result |
|---|---|---|
| Built-in | Nothing | One solid per flat or bent region |
| OCP | `build123d` | A single solid for the whole board where possible |

The viewer uses the built-in exporter, except on KiCad 11 when `build123d` is installed in the plugin's environment. On KiCad 7 to 10 do not install `build123d` into KiCad's own Python, as its libraries conflict with KiCad's. Use the command line instead.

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
| `--backend native`, `ocp` or `auto` | Exporter to use. `auto` takes OCP when it is installed |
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

1. The board is cut into flat and bent regions at the bend lines, as for the 3D view (see [the maths](math/README.md)).
2. Cutting turns the arcs of the board outline into short lines. `outline_arcs.py` compares each region's edges with the original outline to find the arcs again, so that they stay true circles in the STEP file.
3. `step_regions.py` turns each region into a closed solid. A flat region is a slab: flat top and bottom, flat sides along straight edges and cylindrical sides along arcs. A bent region is a piece of tube: two cylinders with radius `R` and `R + thickness`, closed by flat sides.
4. Stiffeners are flat slabs on top of or below the region that contains them.
5. `step_writer.py` writes points and edges once and reuses them, which is what makes each solid closed. Neighbouring regions are separate solids that touch.
6. `step_models.py` adds each component model with its position. A model used several times is stored once.
