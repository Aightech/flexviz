"""Places the 3D models of the components in the STEP file."""

import math
import os

try:
    from .vectors import _normalize, _sub, _add, _scale
    from .bend_transform import (
        transform_point, _rotation_matrix_around_axis, _apply_rotation, _multiply_matrices,
    )
    from .planar_subdivision import find_containing_region
except ImportError:
    from vectors import _normalize, _sub, _add, _scale
    from bend_transform import (
        transform_point, _rotation_matrix_around_axis, _apply_rotation, _multiply_matrices,
    )
    from planar_subdivision import find_containing_region

try:
    from .step_regions import _compute_region_normal, _recipe_with_fold_defs
except ImportError:
    from step_regions import _compute_region_normal, _recipe_with_fold_defs


def _resolve_model_path_for_step(model_path, pcb_dir=None, pcb=None,
                                  include_wrl=False):
    """Resolve a component model path, preferring STEP over WRL.

    For WRL models, checks if a STEP version exists in the same folder.
    Only returns WRL paths if include_wrl is True and no STEP alternative exists.

    Returns:
        Resolved absolute path, or None if not found/not allowed.
    """
    try:
        from .model_loader import expand_kicad_vars
    except ImportError:
        from model_loader import expand_kicad_vars

    resolved = expand_kicad_vars(model_path, pcb_dir, pcb)
    if resolved is None:
        return None

    ext = os.path.splitext(resolved)[1].lower()

    if ext in ('.step', '.stp'):
        return resolved

    if ext in ('.wrl', '.vrml'):
        # Check if a STEP version exists in the same folder
        base = os.path.splitext(resolved)[0]
        for step_ext in ('.step', '.stp'):
            step_path = base + step_ext
            if os.path.exists(step_path):
                return step_path

        # No STEP alternative — only return WRL if explicitly allowed
        if include_wrl:
            return resolved
        return None

    # Other formats — skip for STEP export
    return None


def _compute_component_placement(comp, model_info, thickness, regions):
    """Compute the STEP placement (origin, z_axis, x_axis) for a component.

    Uses the same transform chain as the viewer (model_loader.py):
    scale → model rotation → model offset → component rotation →
    back mirror → component position → fold recipe.

    Derives the placement by transforming 4 reference points (origin +
    unit axis tips) through the full chain, then extracting the
    AXIS2_PLACEMENT_3D from the result.

    Returns:
        (origin, z_axis, x_axis) as 3-tuples, or None if placement fails.
    """
    is_back = comp.layer == "B.Cu"

    # Same rotation lambdas as apply_model_transform
    def rot_x(a):
        c, s = math.cos(a), math.sin(a)
        return lambda x, y, z: (x, y*c - z*s, y*s + z*c)
    def rot_y(a):
        c, s = math.cos(a), math.sin(a)
        return lambda x, y, z: (x*c + z*s, y, -x*s + z*c)
    def rot_z(a):
        c, s = math.cos(a), math.sin(a)
        return lambda x, y, z: (x*c - y*s, x*s + y*c, z)

    rx = rot_x(math.radians(model_info.rotate[0]))
    ry = rot_y(math.radians(model_info.rotate[1]))
    rz = rot_z(math.radians(model_info.rotate[2]))
    comp_rz = rot_z(math.radians(-comp.angle))

    def _flat_transform(x, y, z):
        """Apply model → component transform (same as viewer, no fold)."""
        # 1. Scale
        x *= model_info.scale[0]
        y *= model_info.scale[1]
        z *= model_info.scale[2]
        # 2. Model rotation (ZYX)
        x, y, z = rz(x, y, z)
        x, y, z = ry(x, y, z)
        x, y, z = rx(x, y, z)
        # 3. Model offset
        # KiCad stores model offset in the model's Y-up frame (OpenGL/STEP/VRML
        # convention used by KiCad's 3D viewer); this transform chain operates
        # in the PCB's Y-down frame, so the Y component must be negated.
        x += model_info.offset[0]
        y -= model_info.offset[1]
        z += model_info.offset[2]
        # 4. Component rotation
        x, y, z = comp_rz(x, y, z)
        # 5. Back layer
        if is_back:
            z = -z - thickness
        # 6. Component position
        x += comp.center[0]
        y += comp.center[1]
        return (x, y, z)

    # Transform 4 reference points to get the full placement
    origin_flat = _flat_transform(0, 0, 0)
    x_tip_flat = _flat_transform(1, 0, 0)
    y_tip_flat = _flat_transform(0, 1, 0)
    z_tip_flat = _flat_transform(0, 0, 1)

    # Apply fold recipe
    containing_region = find_containing_region(comp.center, regions)
    if containing_region is not None and containing_region.fold_recipe:
        recipe_defs = _recipe_with_fold_defs(containing_region.fold_recipe)

        origin_3d = transform_point((origin_flat[0], origin_flat[1]), recipe_defs)
        normal = _compute_region_normal(containing_region, recipe_defs)
        n = _normalize(normal)
        origin_3d = _add(origin_3d, _scale(n, origin_flat[2]))

        # Build cumulative fold rotation for axis directions
        cum_rot = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        for entry in recipe_defs:
            f = entry[0]
            c = entry[1]
            back = entry[2] if len(entry) > 2 else False
            if c == "AFTER":
                f_axis_3d = _apply_rotation(cum_rot, (f.axis[0], f.axis[1], 0.0))
                rotation_angle = -f.angle if back else f.angle
                fold_rot = _rotation_matrix_around_axis(f_axis_3d, rotation_angle)
                cum_rot = _multiply_matrices(fold_rot, cum_rot)

        # Transform axis directions through fold rotation
        x_dir_flat = _sub(x_tip_flat, origin_flat)
        z_dir_flat = _sub(z_tip_flat, origin_flat)
        x_axis = _normalize(_apply_rotation(cum_rot, x_dir_flat))
        z_axis = _normalize(_apply_rotation(cum_rot, z_dir_flat))
        origin = origin_3d
    else:
        origin = origin_flat
        x_axis = _normalize(_sub(x_tip_flat, origin_flat))
        z_axis = _normalize(_sub(z_tip_flat, origin_flat))

    return origin, z_axis, x_axis


def _export_component_models(writer, board_geometry, regions, thickness,
                              pcb_dir=None, pcb=None, include_wrl=False):
    """Export 3D component models in the STEP file.

    For STEP source models: embeds the original B-Rep entities directly
    (preserving exact geometry) and positions via REPRESENTATION_RELATIONSHIP.
    For WRL source models: tessellates to triangle mesh as fallback.

    Identical STEP models are embedded once and reused across all instances.
    """
    try:
        from .model_loader import load_model, apply_model_transform
    except ImportError:
        from model_loader import load_model, apply_model_transform

    # Cache: resolved_path -> list of brep_ids (for STEP) or LoadedModel (for WRL)
    step_embed_cache = {}   # path -> [brep_id, ...]
    wrl_mesh_cache = {}     # path -> LoadedModel or None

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
            is_step = ext in ('.step', '.stp')

            if is_step:
                # Embed STEP B-Rep directly (exact geometry, much smaller)
                if resolved not in step_embed_cache:
                    brep_ids = writer.embed_step_file(resolved)
                    step_embed_cache[resolved] = brep_ids

                brep_ids = step_embed_cache[resolved]
                if brep_ids:
                    # Compute placement transform for this component
                    placement = _compute_component_placement(
                        comp, model_info, thickness, regions)
                    if placement:
                        origin, z_axis, x_axis = placement
                        writer.add_sub_assembly(brep_ids, comp.reference,
                                                origin, z_axis, x_axis)
            else:
                # WRL: tessellate to triangles (fallback)
                if resolved not in wrl_mesh_cache:
                    wrl_mesh_cache[resolved] = load_model(resolved)
                loaded = wrl_mesh_cache[resolved]
                if loaded is None:
                    continue

                is_back = comp.layer == "B.Cu"
                transformed_mesh = apply_model_transform(
                    loaded.mesh, comp.center, comp.angle,
                    model_info.offset, model_info.scale,
                    model_info.rotate, thickness, is_back,
                )

                if not transformed_mesh.vertices or not transformed_mesh.faces:
                    continue

                # Apply fold recipe if component is in a folded region
                containing_region = find_containing_region(comp.center, regions)
                if containing_region is not None and containing_region.fold_recipe:
                    recipe_defs = _recipe_with_fold_defs(containing_region.fold_recipe)
                    normal = _compute_region_normal(containing_region, recipe_defs)
                    n = _normalize(normal)
                    verts_3d = []
                    for v in transformed_mesh.vertices:
                        base_3d = transform_point((v[0], v[1]), recipe_defs)
                        verts_3d.append(_add(base_3d, _scale(n, v[2])))
                else:
                    verts_3d = [(v[0], v[1], v[2])
                                for v in transformed_mesh.vertices]

                tri_faces = []
                for face in transformed_mesh.faces:
                    if len(face) == 3:
                        tri_faces.append(face)
                    elif len(face) == 4:
                        tri_faces.append((face[0], face[1], face[2]))
                        tri_faces.append((face[0], face[2], face[3]))

                brep_id = writer.build_tessellated_solid(verts_3d, tri_faces)
                if brep_id is not None:
                    writer.add_body(brep_id, comp.reference)

            break  # Only use first valid model per component
