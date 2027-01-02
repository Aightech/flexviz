"""
STEP export of the folded board, in pure Python.

The board becomes one solid with exact planes, cylinders and arcs, in CAD
coordinates (Y up). Stiffeners are separate solids, and component models are
copied from their own STEP files. `docs/STEP_EXPORT.md` describes the steps.
"""

import traceback

try:
    from .board_frame import part_frame
    from .exact_outline import exact_contour
    from .planar_subdivision import split_board_into_regions
    from .regions import Region
    from .step_board import add_slabs
    from .step_models import _compute_component_placement, _export_component_models  # noqa: F401
    from .step_writer import StepWriter
    from .stiffener import extract_stiffeners
except ImportError:
    from board_frame import part_frame
    from exact_outline import exact_contour
    from planar_subdivision import split_board_into_regions
    from regions import Region
    from step_board import add_slabs
    from step_models import _compute_component_placement, _export_component_models  # noqa: F401
    from step_writer import StepWriter
    from stiffener import extract_stiffeners


def board_to_step_native(board_geometry, markers, filename, config=None,
                         pcb=None, stiffeners=None, pcb_dir=None,
                         include_models=False, include_wrl_models=False,
                         bbox_models=False, problems=None):
    """
    Export the folded board to a STEP file.

    Args:
        board_geometry: BoardGeometry from geometry.py
        markers: list of FoldMarker objects
        filename: output .step file path
        config: FlexConfig, to find stiffeners when `stiffeners` is not given
        pcb: KiCadPCB, for stiffeners and for models embedded in the board
        stiffeners: list of StiffenerRegion
        pcb_dir: folder of the board, for relative model paths
        include_models: add the 3D models of the components
        include_wrl_models: also add models that only exist as WRL, as triangles
        bbox_models: only for board_to_step_ocp, accepted so that both take the
            same arguments. Full models are exported instead.
        problems: list that gets a message when the export fails

    Returns:
        True on success, False on error
    """
    try:
        if bbox_models:
            print("STEP export: --bbox-models needs the ocp backend; "
                  "the native writer is exporting full models instead")
        if len(board_geometry.outline.vertices) < 3:
            raise ValueError("The board has no outline")
        writer = StepWriter(mirror_y=True)
        thickness = board_geometry.thickness
        outline, *holes = contours = [
            exact_contour(shape.vertices, shape.segments)
            for shape in [board_geometry.outline, *board_geometry.cutouts]]
        regions = split_board_into_regions(
            outline.vertices, [hole.vertices for hole in holes], markers, num_bend_subdivisions=1)
        add_slabs(writer, regions, contours, -thickness, 0.0, "FLEX_PCB")

        if stiffeners is None and config is not None and pcb is not None:
            stiffeners = extract_stiffeners(pcb, config)
        for i, stiffener in enumerate(stiffeners or []):
            _add_stiffener(writer, stiffener, regions, thickness, f"STIFFENER_{i}")

        if include_models:
            _export_component_models(writer, board_geometry, regions, thickness,
                                     pcb_dir=pcb_dir, pcb=pcb, include_wrl=include_wrl_models)
        writer.write(filename)
        return True
    except Exception as error:
        print(f"STEP export error: {error}")
        if not isinstance(error, ValueError):
            traceback.print_exc()
        if problems is not None:
            problems.append(str(error))
        return False


def _add_stiffener(writer, stiffener, regions, thickness, name):
    """Add a stiffener. It is rigid, so it moves with the region at its centre."""
    hole_segments = stiffener.cutout_segments or [None] * len(stiffener.cutouts)
    outline, *holes = contours = [
        exact_contour(stiffener.outline, stiffener.segments),
        *(exact_contour(*hole) for hole in zip(stiffener.cutouts, hole_segments))]
    low = 0.0 if stiffener.side == "top" else -thickness - stiffener.thickness
    region = Region(outline=outline.vertices, holes=[hole.vertices for hole in holes], index=0)
    add_slabs(writer, [region], contours, low, low + stiffener.thickness, name,
              shapes=[part_frame(stiffener.centroid, regions)])
