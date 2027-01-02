"""Places the 3D models of the components in the STEP file."""

import math
import os

try:
    from .bend_transform import _apply_rotation, _multiply_matrices
    from .board_frame import part_frame
    from .model_loader import expand_kicad_vars, load_model
    from .step_align import shift_to_mesh
    from .vectors import _add, _scale
except ImportError:
    from bend_transform import _apply_rotation, _multiply_matrices
    from board_frame import part_frame
    from model_loader import expand_kicad_vars, load_model
    from step_align import shift_to_mesh
    from vectors import _add, _scale

STEP_ENDINGS = (".step", ".stp")
MESH_ENDINGS = (".wrl", ".vrml")


def _resolve_model_path_for_step(model_path, pcb_dir=None, pcb=None, include_wrl=False):
    """Find the file of a model, or None when it cannot be exported.

    For a WRL model, a STEP file with the same name is preferred. The WRL file
    itself is returned only with `include_wrl`.
    """
    path = expand_kicad_vars(model_path, pcb_dir, pcb)
    base, ending = os.path.splitext(path or model_path)
    if path and ending.lower() in STEP_ENDINGS:
        return path
    if ending.lower() in MESH_ENDINGS:
        for other in STEP_ENDINGS:
            found = expand_kicad_vars(base + other, pcb_dir, pcb)
            if found and os.path.exists(found):
                return found
        return path if include_wrl else None
    return None


def _shift_of_model(model_path, step_path, pcb_dir=None, pcb=None) -> tuple:
    """How far to move a STEP file, in its own axes, to be where the model of the footprint is.

    Only needed when the footprint names a WRL file and the STEP file stands in for it.
    """
    original = expand_kicad_vars(model_path, pcb_dir, pcb)
    if not original or not original.lower().endswith(MESH_ENDINGS):
        return (0.0, 0.0, 0.0)
    loaded = load_model(original)
    return shift_to_mesh(step_path, loaded.mesh.vertices if loaded else [])


def models_not_exported(board_geometry, pcb_dir=None, pcb=None, include_wrl=False) -> list:
    """Visible models that a STEP export leaves out.

    Returns:
        (component reference, model path as in the board, reason) for each one
    """
    reasons = {}
    left_out = []
    for component in board_geometry.components:
        for model in component.models or []:
            if model.hide:
                continue
            if model.path not in reasons:
                found = _resolve_model_path_for_step(model.path, pcb_dir, pcb, include_wrl)
                there = expand_kicad_vars(model.path, pcb_dir, pcb)
                reasons[model.path] = None if found else "no STEP file" if there else "not found"
            if reasons[model.path]:
                left_out.append((component.reference, model.path, reasons[model.path]))
    return left_out


def _turn(axis: int, degrees: float) -> list:
    """Matrix of a turn around X (0), Y (1) or Z (2)."""
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    a, b = (axis + 1) % 3, (axis + 2) % 3
    matrix = [[float(i == j) for j in range(3)] for i in range(3)]
    matrix[a][a], matrix[a][b], matrix[b][a], matrix[b][b] = cos, -sin, sin, cos
    return matrix


def _model_axes(component, model, thickness, regions):
    """Where the origin and the X, Y and Z axes of a model end up on the folded board.

    KiCad places models in a frame with Y up. The board has Y down, so Y is
    mirrored at the end and the axes are left-handed. `model_layer.model_matrix`
    does the same for the viewer.
    """
    back = component.layer == "B.Cu"
    turn = _turn(2, component.angle)
    if back:
        turn = _multiply_matrices(turn, [[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    offset = _apply_rotation(turn, model.offset)
    for axis in (2, 1, 0):
        turn = _multiply_matrices(turn, _turn(axis, -model.rotate[axis]))

    x, y = component.center
    origin = (x + offset[0], y - offset[1], offset[2] - (thickness if back else 0.0))
    axes = [(turn[0][i], -turn[1][i], turn[2][i]) for i in range(3)]

    frame = part_frame(component.center, regions)
    return frame.at(origin, origin[2]), [frame.direction(axis) for axis in axes]


def _compute_component_placement(comp, model_info, thickness, regions):
    """Placement of a model on the folded board, in KiCad's coordinates (Y down).

    Returns:
        (origin, z_axis, x_axis). To get CAD coordinates, change the sign of each Y.
        The Y axis of the model is then z_axis x x_axis.
    """
    origin, (x_axis, _, z_axis) = _model_axes(comp, model_info, thickness, regions)
    return origin, z_axis, x_axis


def _export_component_models(writer, board_geometry, regions, thickness, pcb_dir=None, pcb=None, include_wrl=False):
    """Add the visible models of all components to the STEP file.

    A STEP model is copied into the file once, and placed for each component. A WRL
    model becomes a solid of triangles.
    """
    files, embedded, shifts = {}, {}, {}
    for component in board_geometry.components:
        for model in component.models or []:
            if model.hide:
                continue
            if model.path not in files:
                files[model.path] = _resolve_model_path_for_step(model.path, pcb_dir, pcb, include_wrl)
            path = files[model.path]
            if path is None:
                continue
            origin, axes = _model_axes(component, model, thickness, regions)
            if path.lower().endswith(STEP_ENDINGS):
                if path not in embedded:
                    embedded[path] = writer.embed_step_file(path)
                    if not embedded[path]:
                        print(f"STEP export: no shapes found in {path}")
                if model.path not in shifts:
                    shifts[model.path] = _shift_of_model(model.path, path, pcb_dir, pcb)
                for axis, distance in zip(axes, shifts[model.path]):
                    origin = _add(origin, _scale(axis, distance))
                writer.add_part(embedded[path], component.reference, origin, axes[2], axes[0])
            else:
                _add_mesh(writer, load_model(path), component.reference, origin, axes, model.scale)


def _add_mesh(writer, loaded, name, origin, axes, scale):
    if loaded is None:
        return
    def place(vertex):
        for axis, value, factor in zip(axes, vertex, scale):
            yield _scale(axis, value * factor)
    points = []
    for vertex in loaded.mesh.vertices:
        x, y, z = place(vertex)
        points.append(_add(origin, _add(x, _add(y, z))))
    triangles = []
    for face in loaded.mesh.faces:
        # The axes are left-handed, which turns the faces inside out
        triangles += [(face[0], face[i + 1], face[i]) for i in range(1, len(face) - 1)]
    solid = writer.build_tessellated_solid(points, triangles)
    if solid is not None:
        writer.add_body(solid, name)


def describe_left_out(left_out, most: int = 8) -> str:
    """Text about the models that are not in the file, or "" when all are."""
    if not left_out:
        return ""
    parts: dict = {}
    for reference, path, reason in left_out:
        parts.setdefault((path, reason), []).append(reference)
    lines = [f"{os.path.basename(path)} ({reason}): {', '.join(names[:4])}{' ...' if len(names) > 4 else ''}"
             for (path, reason), names in parts.items()]
    if len(lines) > most:
        lines[most:] = [f"... and {len(lines) - most} more files"]
    return f"\n\n{len(left_out)} models are missing from the file:\n" + "\n".join(lines)
