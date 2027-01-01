"""
STEP file export using build123d/OCP (OpenCASCADE) backend.

Produces exact B-Rep geometry: circular arcs stay as true circles,
bend zones are exact cylindrical surfaces via revolve, and fillets
in the revolve profile become exact toroidal surfaces.

Requires: build123d >= 0.5.0  (pip install build123d)

This is a parallel export path to step_export.py (pure Python).
Use when running outside KiCad's restricted Python environment
(IPC API mode or command-line).
"""


# ---------- conditional imports -----------------------------------------

try:
    from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir, gp_Trsf
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    if not hasattr(TopoDS, "Shell_s"):
        raise ImportError("OCP 8 renamed the functions used here")
    try:
        from .ocp_shapes import _build_stiffener_ocp
        from .ocp_shell import _build_unified_pcb_ocp
    except ImportError:
        from ocp_shapes import _build_stiffener_ocp
        from ocp_shell import _build_unified_pcb_ocp
    OCP_AVAILABLE = True
except ImportError:
    OCP_AVAILABLE = False

try:
    from .planar_subdivision import split_board_into_regions
    from .step_export import _resolve_model_path_for_step, _compute_component_placement
    from .stiffener import extract_stiffeners
    from .step_writer import _normalize, _cross
except ImportError:
    from planar_subdivision import split_board_into_regions
    from step_export import _resolve_model_path_for_step, _compute_component_placement
    from stiffener import extract_stiffeners
    from step_writer import _normalize, _cross


# =====================================================================
# Public API
# =====================================================================

def is_ocp_available() -> bool:
    """Check if build123d/OCP backend is available."""
    return OCP_AVAILABLE


def board_to_step_ocp(board_geometry, markers, filename, config=None,
                      pcb=None, stiffeners=None, pcb_dir=None,
                      include_models=False, include_wrl_models=False,
                      bbox_models=False):
    """
    Export board geometry to STEP using build123d/OCP for exact B-Rep.

    Same signature as board_to_step_native for drop-in replacement.
    Returns True on success, False on error.
    """
    if not OCP_AVAILABLE:
        raise ImportError(
            "build123d is required for OCP export. "
            "Install with: pip install build123d"
        )

    try:
        thickness = board_geometry.thickness
        original_segments = (
            board_geometry.outline.segments
            if board_geometry.outline.segments else []
        )

        # Gather circle cutout / drill hole info for exact hole geometry
        circle_holes = []  # list of (cx, cy, radius)
        if pcb is not None:
            try:
                for cc in (pcb.get_circle_cutouts() or []):
                    circle_holes.append((cc.center_x, cc.center_y, cc.radius))
            except Exception:
                pass
            try:
                for dh in (pcb.get_drill_holes() or []):
                    circle_holes.append((dh.center_x, dh.center_y, dh.diameter / 2))
            except Exception:
                pass

        # Gather cutout segment info for arc recovery in holes
        cutout_segments = []
        for c in board_geometry.cutouts:
            cutout_segments.append(c.segments if c.segments else [])

        outline_2d = list(board_geometry.outline.vertices)
        if len(outline_2d) < 3:
            return False
        holes_2d = [list(c.vertices) for c in board_geometry.cutouts]

        regions = split_board_into_regions(
            outline_2d, holes_2d, markers,
            num_bend_subdivisions=1,
            arc_segments=original_segments,
        )

        # Note: we do NOT snap outline vertices onto arc circles here.
        # Snapping moves fold boundary vertices off the fold line, causing
        # mismatches between flat and bend faces.  Instead, _point_on_arc
        # uses adaptive tolerance (15% radius) to match chord-displaced
        # vertices, and the B-spline bend surface handles arcs via grid
        # sampling.

        # --- build unified PCB solid (single shell, no boolean fuse) ------
        pcb_solid = _build_unified_pcb_ocp(
            regions, thickness, original_segments, circle_holes,
            cutout_segments)

        if pcb_solid is None:
            return False

        all_solids = [pcb_solid]

        # --- stiffeners ---------------------------------------------------
        if stiffeners is None and config is not None and pcb is not None:
            if config.has_stiffener:
                stiffeners = extract_stiffeners(pcb, config)

        if stiffeners:
            for stiff in stiffeners:
                s = _build_stiffener_ocp(
                    stiff, regions, thickness)
                if s is not None:
                    all_solids.append(s)

        # --- mirror Y: KiCad Y-down → CAD Y-up ----------------------------
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        from OCP.BRepLib import BRepLib
        mirror_trsf = gp_Trsf()
        mirror_trsf.SetMirror(gp_Ax2(
            gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0)))  # mirror across XZ plane
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps
        mirrored_shapes = []
        for s in all_solids:
            xform = BRepBuilderAPI_Transform(s.wrapped, mirror_trsf, True)
            xform.Build()
            shape = xform.Shape()
            # Mirror flips face normals → reverse if volume is negative
            props = GProp_GProps()
            BRepGProp.VolumeProperties_s(shape, props)
            if props.Mass() < 0:
                shape.Reverse()
            mirrored_shapes.append(shape)

        # --- export -------------------------------------------------------
        if include_models and board_geometry.components:
            _write_step_with_models(
                mirrored_shapes, board_geometry, regions, thickness,
                filename, pcb_dir=pcb_dir, pcb=pcb,
                include_wrl=include_wrl_models,
                mirror_trsf=mirror_trsf,
                bbox_models=bbox_models,
            )
        else:
            _write_step_assembly(mirrored_shapes, filename)

        return True

    except Exception as e:
        print(f"OCP STEP export error: {e}")
        import traceback
        traceback.print_exc()
        return False


# =====================================================================
# XDE assembly writers
# =====================================================================

def _unwrap(shape):
    """Get raw OCP TopoDS_Shape from either a build123d wrapper or raw shape."""
    return shape.wrapped if hasattr(shape, 'wrapped') else shape


def _write_step_assembly(shapes, filename):
    """Write STEP with named bodies: FLEX_PCB + STIFFENER_0 … STIFFENER_N.

    ``shapes`` is a list of OCP TopoDS_Shape or build123d wrappers.
    First element is the PCB body, rest are stiffeners.
    """
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    from OCP.TDataStd import TDataStd_Name
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_StepModelType
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRep import BRep_Builder
    from OCP.TopLoc import TopLoc_Location as TL

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("XDE"))
    app.InitDocument(doc)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    # Root assembly
    builder = BRep_Builder()
    empty = TopoDS_Compound()
    builder.MakeCompound(empty)
    root = shape_tool.AddShape(empty, True)
    TDataStd_Name.Set_s(root, TCollection_ExtendedString("FlexPCB_Assembly"))

    # PCB body
    pcb_label = shape_tool.AddShape(_unwrap(shapes[0]), False)
    TDataStd_Name.Set_s(pcb_label, TCollection_ExtendedString("FLEX_PCB"))
    shape_tool.AddComponent(root, pcb_label, TL())

    # Stiffeners
    for idx, s in enumerate(shapes[1:]):
        lbl = shape_tool.AddShape(_unwrap(s), False)
        TDataStd_Name.Set_s(
            lbl, TCollection_ExtendedString(f"STIFFENER_{idx}"))
        shape_tool.AddComponent(root, lbl, TL())

    shape_tool.UpdateAssemblies()

    # Disable pcurve output — reduces file size by ~70% with no geometry loss
    from OCP.Interface import Interface_Static
    Interface_Static.SetIVal_s("write.surfacecurve.mode", 0)

    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.Transfer(doc, STEPControl_StepModelType.STEPControl_AsIs)
    status = writer.Write(filename)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP write failed with status {status}")


# =====================================================================
# XDE assembly writer  (shared geometry for component models)
# =====================================================================

def _write_step_with_models(pcb_solids, board_geometry, regions, thickness,
                            filename, pcb_dir=None, pcb=None, include_wrl=False,
                            mirror_trsf=None, bbox_models=False):
    """
    Write STEP using XCAF/XDE assembly structure.

    Each unique STEP model is embedded once; instances reference it via
    placement transforms.  ``mirror_trsf`` (Y-flip) is baked into each
    placement so the entire assembly is in CAD Y-up coordinates.

    With ``bbox_models=True``, components are represented as lightweight
    bounding boxes instead of full 3D geometry.
    """
    import os
    from build123d import import_step as bd_import_step, Box, Compound
    from OCP.gp import gp_Trsf, gp_Ax3
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool
    from OCP.TDataStd import TDataStd_Name
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_StepModelType
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.TopoDS import TopoDS_Compound
    from OCP.BRep import BRep_Builder
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

    # --- create XDE document -------------------------------------------
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("XDE"))
    app.InitDocument(doc)
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    # --- root assembly (empty compound) --------------------------------
    builder = BRep_Builder()
    empty_compound = TopoDS_Compound()
    builder.MakeCompound(empty_compound)
    root_label = shape_tool.AddShape(empty_compound, True)
    TDataStd_Name.Set_s(
        root_label, TCollection_ExtendedString("FlexPCB_Assembly"))

    # --- add PCB body + stiffeners (already mirrored) ------------------
    pcb_label = shape_tool.AddShape(_unwrap(pcb_solids[0]), False)
    TDataStd_Name.Set_s(pcb_label, TCollection_ExtendedString("FLEX_PCB"))
    shape_tool.AddComponent(root_label, pcb_label, TopLoc_Location())

    for idx, s in enumerate(pcb_solids[1:]):
        lbl = shape_tool.AddShape(_unwrap(s), False)
        TDataStd_Name.Set_s(
            lbl, TCollection_ExtendedString(f"STIFFENER_{idx}"))
        shape_tool.AddComponent(root_label, lbl, TopLoc_Location())

    # --- collect component model instances -----------------------------
    step_cache = {}        # resolved_path -> Shape
    bbox_cache = {}        # resolved_path -> (dx, dy, dz) bounding box dims
    proto_labels = {}      # resolved_path -> TDF_Label (XDE prototype)

    for comp in board_geometry.components:
        if not comp.models:
            continue

        for model_info in comp.models:
            if model_info.hide:
                continue

            resolved = _resolve_model_path_for_step(
                model_info.path, pcb_dir, pcb, include_wrl)
            if resolved is None:
                continue

            ext = os.path.splitext(resolved)[1].lower()
            if ext not in ('.step', '.stp'):
                continue

            # Import unique model once
            if resolved not in step_cache:
                try:
                    step_cache[resolved] = bd_import_step(resolved)
                except Exception:
                    step_cache[resolved] = None
                    continue

            model_shape = step_cache[resolved]
            if model_shape is None:
                continue

            # For bbox mode: compute bounding box from imported model
            if bbox_models:
                if resolved not in bbox_cache:
                    bb = Bnd_Box()
                    BRepBndLib.Add_s(model_shape.wrapped, bb)
                    xmin, ymin, zmin, xmax, ymax, zmax = bb.Get()
                    bbox_cache[resolved] = (
                        xmax - xmin, ymax - ymin, zmax - zmin,
                        xmin, ymin, zmin)

                # Create a box prototype for this model
                proto_key = resolved + "_bbox"
                if proto_key not in proto_labels:
                    dx, dy, dz, ox, oy, oz = bbox_cache[resolved]
                    if dx > 0.01 and dy > 0.01 and dz > 0.01:
                        box_shape = BRepPrimAPI_MakeBox(
                            gp_Pnt(ox, oy, oz), dx, dy, dz).Shape()
                        lbl = shape_tool.AddShape(box_shape, False)
                        name = os.path.splitext(
                            os.path.basename(resolved))[0] + "_bbox"
                        TDataStd_Name.Set_s(
                            lbl, TCollection_ExtendedString(name))
                        proto_labels[proto_key] = lbl
                resolved_key = proto_key
            else:
                # Register full model prototype in XDE once
                if resolved not in proto_labels:
                    lbl = shape_tool.AddShape(model_shape.wrapped, False)
                    name = os.path.splitext(os.path.basename(resolved))[0]
                    TDataStd_Name.Set_s(
                        lbl, TCollection_ExtendedString(name))
                    proto_labels[resolved] = lbl
                resolved_key = resolved

            if resolved_key not in proto_labels:
                continue

            # Compute placement
            placement = _compute_component_placement(
                comp, model_info, thickness, regions)
            if placement is None:
                continue
            origin, z_axis, x_axis = placement

            # Apply Y-mirror to the placement (KiCad Y-down → CAD Y-up)
            if mirror_trsf is not None:
                origin = (origin[0], -origin[1], origin[2])
                z_axis = (z_axis[0], -z_axis[1], z_axis[2])
                x_axis = (x_axis[0], -x_axis[1], x_axis[2])

            try:
                # Build the model→world affine matrix directly.
                # Columns = where model's X, Y, Z axes end up; translation = origin.
                y_axis = _normalize(_cross(z_axis, x_axis))
                trsf = gp_Trsf()
                trsf.SetValues(
                    x_axis[0], y_axis[0], z_axis[0], origin[0],
                    x_axis[1], y_axis[1], z_axis[1], origin[1],
                    x_axis[2], y_axis[2], z_axis[2], origin[2])

                shape_tool.AddComponent(
                    root_label, proto_labels[resolved_key],
                    TopLoc_Location(trsf))
            except Exception:
                continue

            break  # first valid model per component

    shape_tool.UpdateAssemblies()

    # --- write STEP ----------------------------------------------------
    # Disable pcurve output — reduces file size by ~70% with no geometry loss
    from OCP.Interface import Interface_Static
    Interface_Static.SetIVal_s("write.surfacecurve.mode", 0)

    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.Transfer(doc, STEPControl_StepModelType.STEPControl_AsIs)
    status = writer.Write(filename)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"STEP write failed with status {status}")
