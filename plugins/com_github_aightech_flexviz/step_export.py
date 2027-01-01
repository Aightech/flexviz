"""
STEP file export for flex PCB visualization.

Pure Python — no external dependencies. Uses StepWriter to emit B-Rep geometry
(PLANE + CYLINDRICAL_SURFACE) directly to STEP AP214 format.
"""


try:
    from .step_writer import StepWriter
    from .vectors import _normalize, _add, _scale
    from .bend_transform import transform_point
    from .planar_subdivision import split_board_into_regions, find_containing_region
    from .stiffener import extract_stiffeners
except ImportError:
    from step_writer import StepWriter
    from vectors import _normalize, _add, _scale
    from bend_transform import transform_point
    from planar_subdivision import split_board_into_regions, find_containing_region
    from stiffener import extract_stiffeners

try:
    from .step_regions import (
        _recipe_with_fold_defs, _compute_region_normal, _is_bend_region,
        _build_bend_region_solid, _build_flat_region_solid,
    )
    from .step_models import _export_component_models, _compute_component_placement  # noqa: F401
except ImportError:
    from step_regions import (
        _recipe_with_fold_defs, _compute_region_normal, _is_bend_region,
        _build_bend_region_solid, _build_flat_region_solid,
    )
    from step_models import _export_component_models, _compute_component_placement  # noqa: F401


def is_step_export_available():
    """STEP export is always available (pure Python)."""
    return True


def board_to_step_native(board_geometry, markers, filename, config=None,
                         pcb=None, stiffeners=None, pcb_dir=None,
                         include_models=False, include_wrl_models=False,
                         bbox_models=False):
    """
    Export board geometry to STEP file using pure Python.

    Args:
        board_geometry: BoardGeometry from geometry.py
        markers: list of FoldMarker objects
        filename: output .step file path
        config: FlexConfig (optional, for stiffener settings)
        pcb: KiCadPCB (optional, for stiffener extraction)
        stiffeners: pre-extracted stiffener list (optional)
        pcb_dir: directory of PCB file for resolving model paths
        include_models: if True, export 3D component models
        include_wrl_models: if True, also export WRL-only models (no STEP equivalent)
        bbox_models: accepted for signature parity with board_to_step_ocp;
            bounding-box model approximation is an OCP-only feature, so the
            native writer exports the full models instead

    Returns:
        True on success, False on error
    """
    try:
        writer = StepWriter()
        thickness = board_geometry.thickness

        # Capture original arc segments for arc recovery
        original_segments = board_geometry.outline.segments if board_geometry.outline.segments else []

        # Capture circle cutout and drill hole info for exact circle recovery
        circle_cutouts = None
        drill_holes = None
        if pcb is not None:
            try:
                circle_cutouts = pcb.get_circle_cutouts()
                drill_holes = pcb.get_drill_holes()
            except Exception:
                pass  # Non-critical: falls back to polygon path

        # Get outline as list of (x,y) tuples
        outline_2d = list(board_geometry.outline.vertices)
        if len(outline_2d) < 3:
            return False
        holes_2d = [list(c.vertices) for c in board_geometry.cutouts]

        # Split board into regions (1 subdivision for STEP — smooth cylinders)
        regions = split_board_into_regions(
            outline_2d, holes_2d, markers,
            num_bend_subdivisions=1
        )

        # Build each region as its own independent solid.
        # Reset the edge cache between regions to prevent cross-region
        # edge sharing which causes non-manifold topology (edges used
        # by more than 2 faces) when faces from different regions
        # reference the same edge entity.
        for region in regions:
            writer._edge_cache = {}
            recipe_defs = _recipe_with_fold_defs(region.fold_recipe)

            if _is_bend_region(region.fold_recipe):
                brep_id = _build_bend_region_solid(
                    writer, region, recipe_defs, thickness,
                    original_segments=original_segments,
                )
            else:
                brep_id = _build_flat_region_solid(
                    writer, region, recipe_defs, thickness,
                    original_segments=original_segments,
                    circle_cutouts=circle_cutouts,
                    drill_holes=drill_holes,
                )
            if brep_id is not None:
                writer.add_body(brep_id, "FLEX_PCB")

        # Handle stiffeners
        if stiffeners is None and config is not None and pcb is not None:
            if config.has_stiffener:
                stiffeners = extract_stiffeners(pcb, config)

        if stiffeners:
            for stiff_idx, stiff in enumerate(stiffeners):
                # Find which region contains the stiffener
                containing_region = find_containing_region(stiff.centroid, regions)
                if containing_region is None:
                    continue

                recipe_defs = _recipe_with_fold_defs(containing_region.fold_recipe)
                stiff_normal = _compute_region_normal(containing_region, recipe_defs)

                # Stiffener is on top or bottom of PCB
                if stiff.side == "bottom":
                    # Offset below PCB (in -normal direction by pcb thickness + stiffener thickness)
                    n = _normalize(stiff_normal)
                    offset_vec = _scale(n, -(thickness + stiff.thickness))
                    outline_3d = [_add(transform_point(p, recipe_defs), offset_vec)
                                  for p in stiff.outline]
                    cutouts_3d = [[_add(transform_point(p, recipe_defs), offset_vec)
                                   for p in cut] for cut in stiff.cutouts]
                    stiff_normal_out = _scale(n, -1.0)
                else:
                    # On top - offset above PCB
                    outline_3d = [transform_point(p, recipe_defs) for p in stiff.outline]
                    cutouts_3d = [[transform_point(p, recipe_defs) for p in cut]
                                  for cut in stiff.cutouts]
                    stiff_normal_out = stiff_normal

                brep_id = writer.build_flat_solid(
                    outline_3d,
                    cutouts_3d if cutouts_3d else None,
                    stiff_normal_out,
                    stiff.thickness
                )
                writer.add_body(brep_id, f"STIFFENER_{stiff_idx}")

        # Handle 3D component models
        if bbox_models:
            print("STEP export: --bbox-models needs the ocp backend; "
                  "the native writer is exporting full models instead")
        if include_models and board_geometry.components:
            _export_component_models(
                writer, board_geometry, regions, thickness,
                pcb_dir=pcb_dir, pcb=pcb,
                include_wrl=include_wrl_models,
            )

        writer.write(filename)
        return True

    except Exception as e:
        print(f"STEP export error: {e}")
        import traceback
        traceback.print_exc()
        return False


