"""Meshes of pads, component boxes and 3D models."""

import math

try:
    from .geometry import PadGeometry, ComponentGeometry, pad_to_polygon, component_to_box
    from .bend_transform import transform_point_and_normal
    from .planar_subdivision import Region, find_containing_region
    from .model_loader import load_model, expand_kicad_vars
    from .triangulation import triangulate_with_holes
    from .mesh_types import Mesh, COLOR_PAD, COLOR_COMPONENT, COLOR_MODEL_3D, get_region_recipe
except ImportError:
    from geometry import PadGeometry, ComponentGeometry, pad_to_polygon, component_to_box
    from bend_transform import transform_point_and_normal
    from planar_subdivision import Region, find_containing_region
    from model_loader import load_model, expand_kicad_vars
    from triangulation import triangulate_with_holes
    from mesh_types import Mesh, COLOR_PAD, COLOR_COMPONENT, COLOR_MODEL_3D, get_region_recipe


def create_pad_mesh(
    pad: PadGeometry,
    z_offset: float,
    regions: list[Region] = None,
    pcb_thickness: float = 0.0
) -> Mesh:
    """
    Create a 3D mesh for a pad.

    For through-hole pads with drill holes, creates an annular ring.
    For SMD pads (no drill), creates a solid pad.

    Args:
        pad: Pad geometry
        z_offset: Z offset for the pad (along surface normal)
        regions: List of Region objects for region-based transformation
        pcb_thickness: PCB thickness for back layer pad positioning

    Returns:
        Mesh representing the pad
    """
    mesh = Mesh()

    # Convert pad to polygon
    poly = pad_to_polygon(pad)

    # Find a fallback region for the pad (used when per-vertex lookup fails)
    fallback_region = None

    if regions:
        # First try the pad center
        fallback_region = find_containing_region(pad.center, regions)

        # If center is in a cutout (drill hole), try small offsets
        if not fallback_region:
            cx, cy = pad.center
            offset = max(pad.drill / 2, 0.3) + 0.1 if pad.drill > 0 else 0.3
            for dx, dy in [(offset, 0), (-offset, 0), (0, offset), (0, -offset)]:
                fallback_region = find_containing_region((cx + dx, cy + dy), regions)
                if fallback_region:
                    break

        # Still not found? Try pad polygon vertices
        if not fallback_region and poly.vertices:
            for v in poly.vertices:
                fallback_region = find_containing_region((v[0], v[1]), regions)
                if fallback_region:
                    break

    # Skip pads completely outside the board (no region found after all fallbacks)
    if regions and not fallback_region:
        return mesh

    fallback_recipe = get_region_recipe(fallback_region) if fallback_region else []

    # Determine if pad is on back layer
    is_back_layer = pad.layer == "B.Cu"

    # Calculate z offset based on layer
    if is_back_layer:
        total_offset = -(pcb_thickness + z_offset)
    else:
        total_offset = z_offset

    # Get 2D vertices for outer pad
    outer_2d = [(v[0], v[1]) for v in poly.vertices]

    # Check if this pad has a drill hole
    has_drill = pad.drill > 0
    hole_2d = []

    if has_drill:
        # Create circular hole at pad center
        cx, cy = pad.center
        r = pad.drill / 2
        n_hole = 12  # Number of vertices for hole circle
        for i in range(n_hole):
            theta = 2 * math.pi * i / n_hole
            hole_2d.append((cx + r * math.cos(theta), cy + r * math.sin(theta)))

    def _transform_vertex(v):
        """Transform a 2D vertex using per-vertex region lookup with fallback."""
        recipe = fallback_recipe
        if regions:
            r = find_containing_region(v, regions)
            if r:
                recipe = get_region_recipe(r)
        v3d, normal = transform_point_and_normal(v, recipe)
        return (
            v3d[0] + normal[0] * total_offset,
            v3d[1] + normal[1] * total_offset,
            v3d[2] + normal[2] * total_offset
        )

    # Transform outer vertices to 3D (per-vertex region lookup)
    outer_3d = []
    outer_indices = []
    for v in outer_2d:
        v3d_offset = _transform_vertex(v)
        outer_3d.append(v3d_offset)
        outer_indices.append(mesh.add_vertex(v3d_offset))

    if has_drill and hole_2d:
        # Transform hole vertices to 3D (per-vertex region lookup)
        hole_3d = []
        hole_indices = []
        for v in hole_2d:
            v3d_offset = _transform_vertex(v)
            hole_3d.append(v3d_offset)
            hole_indices.append(mesh.add_vertex(v3d_offset))

        # Triangulate with hole
        triangles, merged = triangulate_with_holes(outer_2d, [hole_2d])

        # Build mapping from 2D vertices to mesh indices
        all_2d = list(outer_2d) + list(hole_2d)
        all_indices = list(outer_indices) + list(hole_indices)

        # Map merged polygon vertices to mesh indices
        merged_indices = []
        for v2d in merged:
            found = False
            for i, av in enumerate(all_2d):
                if abs(av[0] - v2d[0]) < 0.001 and abs(av[1] - v2d[1]) < 0.001:
                    merged_indices.append(all_indices[i])
                    found = True
                    break
            if not found:
                # Fallback: transform and add
                v3d_offset = _transform_vertex(v2d)
                merged_indices.append(mesh.add_vertex(v3d_offset))

        # Add triangles
        for tri in triangles:
            if is_back_layer:
                mesh.add_triangle(merged_indices[tri[0]], merged_indices[tri[2]], merged_indices[tri[1]], COLOR_PAD)
            else:
                mesh.add_triangle(merged_indices[tri[0]], merged_indices[tri[1]], merged_indices[tri[2]], COLOR_PAD)
    else:
        # No drill hole - simple fan triangulation
        n = len(outer_indices)
        if is_back_layer:
            for i in range(1, n - 1):
                mesh.add_triangle(outer_indices[0], outer_indices[i + 1], outer_indices[i], COLOR_PAD)
        else:
            for i in range(1, n - 1):
                mesh.add_triangle(outer_indices[0], outer_indices[i], outer_indices[i + 1], COLOR_PAD)

    return mesh


def create_component_mesh(
    component: ComponentGeometry,
    height: float,
    regions: list[Region] = None,
    pcb_thickness: float = 0.0
) -> Mesh:
    """
    Create a 3D mesh for a component (as a box).

    Args:
        component: Component geometry
        height: Component height (along surface normal)
        regions: List of Region objects for region-based transformation
        pcb_thickness: PCB thickness for back layer component positioning

    Returns:
        Mesh representing the component
    """
    mesh = Mesh()

    # Get bounding box polygon
    box = component_to_box(component)

    # Find which region the component is in
    # Try center, nearby offsets, box corners, then pad positions
    region_recipe = []

    if regions:
        containing_region = find_containing_region(component.center, regions)

        # If center is in a cutout (drill hole), try small offsets
        if not containing_region:
            cx, cy = component.center
            for dx, dy in [(0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5)]:
                containing_region = find_containing_region((cx + dx, cy + dy), regions)
                if containing_region:
                    break

        if not containing_region and box.vertices:
            for v in box.vertices:
                containing_region = find_containing_region((v[0], v[1]), regions)
                if containing_region:
                    break

        # Try pad positions for through-hole components
        if not containing_region:
            for pad in component.pads:
                containing_region = find_containing_region(pad.center, regions)
                if containing_region:
                    break

        if containing_region:
            region_recipe = get_region_recipe(containing_region)

    # Determine if component is on back layer
    is_back_layer = component.layer == "B.Cu"

    # Transform vertices with per-vertex region lookup
    base_3d = []
    normals = []
    for v in box.vertices:
        recipe = region_recipe
        if regions:
            v_region = find_containing_region((v[0], v[1]), regions)
            if v_region:
                recipe = get_region_recipe(v_region)
        v3d, normal = transform_point_and_normal(v, recipe)
        base_3d.append(v3d)
        normals.append(normal)

    if is_back_layer:
        # Back layer: component extends downward from PCB bottom
        # PCB surface is at base_3d, bottom surface is at -pcb_thickness
        # Component goes from bottom surface to bottom surface - height
        top_3d = [
            (v[0] - n[0] * pcb_thickness, v[1] - n[1] * pcb_thickness, v[2] - n[2] * pcb_thickness)
            for v, n in zip(base_3d, normals)
        ]
        bottom_3d = [
            (v[0] - n[0] * (pcb_thickness + height), v[1] - n[1] * (pcb_thickness + height), v[2] - n[2] * (pcb_thickness + height))
            for v, n in zip(base_3d, normals)
        ]
    else:
        # Front layer: component extends upward from PCB top
        bottom_3d = base_3d
        top_3d = [
            (v[0] + n[0] * height, v[1] + n[1] * height, v[2] + n[2] * height)
            for v, n in zip(base_3d, normals)
        ]

    # Add vertices
    n = len(bottom_3d)
    bottom_indices = [mesh.add_vertex(v) for v in bottom_3d]
    top_indices = [mesh.add_vertex(v) for v in top_3d]

    # Bottom face
    for i in range(1, n - 1):
        mesh.add_triangle(bottom_indices[0], bottom_indices[i + 1], bottom_indices[i], COLOR_COMPONENT)

    # Top face
    for i in range(1, n - 1):
        mesh.add_triangle(top_indices[0], top_indices[i], top_indices[i + 1], COLOR_COMPONENT)

    # Side faces
    for i in range(n):
        j = (i + 1) % n
        mesh.add_quad(
            bottom_indices[i], bottom_indices[j],
            top_indices[j], top_indices[i],
            COLOR_COMPONENT
        )

    return mesh


def create_component_3d_model_mesh(
    component: ComponentGeometry,
    pcb_dir: str,
    pcb_thickness: float,
    regions: list[Region] = None,
    pcb=None
) -> Mesh:
    """
    Create a 3D mesh for a component from its 3D model file.

    Args:
        component: Component geometry with models list
        pcb_dir: Directory of PCB file for path resolution
        pcb_thickness: PCB thickness for back layer positioning
        regions: List of Region objects for region-based transformation
        pcb: KiCadPCB object for extracting embedded models

    Returns:
        Transformed mesh or empty mesh if no model loaded
    """
    mesh = Mesh()

    if not hasattr(component, 'models') or not component.models:
        return mesh

    # Find which region the component is in
    # Try center first, then nearby offsets (for drill hole avoidance),
    # then bounding box corners, then pad positions
    region_recipe = []
    if regions:
        containing_region = find_containing_region(component.center, regions)

        # If center is in a cutout (drill hole), try small offsets around center
        if not containing_region:
            cx, cy = component.center
            for dx, dy in [(0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5)]:
                containing_region = find_containing_region((cx + dx, cy + dy), regions)
                if containing_region:
                    break

        # Try bounding box corners
        if not containing_region:
            box = component_to_box(component)
            if box.vertices:
                for v in box.vertices:
                    containing_region = find_containing_region((v[0], v[1]), regions)
                    if containing_region:
                        break

        # Try pad positions (most reliable for through-hole components)
        if not containing_region:
            for pad in component.pads:
                containing_region = find_containing_region(pad.center, regions)
                if containing_region:
                    break
                # Try pad polygon vertices if pad center is in drill hole
                poly = pad_to_polygon(pad)
                for v in poly.vertices:
                    containing_region = find_containing_region(v, regions)
                    if containing_region:
                        break
                if containing_region:
                    break

        if containing_region:
            region_recipe = get_region_recipe(containing_region)

    # Determine if component is on back layer
    is_back_layer = component.layer == "B.Cu"

    # Try each model until one loads successfully
    for model_ref in component.models:
        if model_ref.hide:
            continue

        # Resolve path (supports ${VAR}, relative paths, and kicad-embed://)
        resolved_path = expand_kicad_vars(model_ref.path, pcb_dir, pcb)
        if not resolved_path:
            continue

        # Load model
        loaded = load_model(resolved_path)
        if not loaded:
            continue

        # Apply transforms to each vertex
        # Transform order (KiCad convention):
        # 1. Scale the model
        # 2. Rotate the model (model's own rotation)
        # 3. Translate by model offset
        # 4. Rotate by component angle
        # 5. If back layer, mirror and offset
        # 6. Transform using region recipe (bend)
        # 7. Translate to component position

        # Pre-compute rotation matrices
        def rot_x(angle):
            c, s = math.cos(angle), math.sin(angle)
            return lambda x, y, z: (x, y * c - z * s, y * s + z * c)

        def rot_y(angle):
            c, s = math.cos(angle), math.sin(angle)
            return lambda x, y, z: (x * c + z * s, y, -x * s + z * c)

        def rot_z(angle):
            c, s = math.cos(angle), math.sin(angle)
            return lambda x, y, z: (x * c - y * s, x * s + y * c, z)

        # Model rotations (convert to radians)
        rx = rot_x(math.radians(model_ref.rotate[0]))
        ry = rot_y(math.radians(model_ref.rotate[1]))
        rz = rot_z(math.radians(model_ref.rotate[2]))

        # Component rotation
        comp_rz = rot_z(math.radians(-component.angle))  # KiCad uses clockwise positive

        # Get surface normal at component center (after bend)
        _, surface_normal = transform_point_and_normal(component.center, region_recipe)

        # Track vertex index mapping (old index -> new index)
        vertex_map = {}

        for old_idx, v in enumerate(loaded.mesh.vertices):
            x, y, z = v

            # 1. Scale
            x *= model_ref.scale[0]
            y *= model_ref.scale[1]
            z *= model_ref.scale[2]

            # 2. Model rotation (ZYX order)
            x, y, z = rz(x, y, z)
            x, y, z = ry(x, y, z)
            x, y, z = rx(x, y, z)

            # 3. Model offset
            x += model_ref.offset[0]
            y += model_ref.offset[1]
            z += model_ref.offset[2]

            # 4. Component rotation
            x, y, z = comp_rz(x, y, z)

            # 5. Back layer handling (flip and offset)
            if is_back_layer:
                z = -z - pcb_thickness

            # Now apply bend transform to (x, y) position relative to component center
            # The Z offset is applied along the transformed surface normal
            local_x = component.center[0] + x
            local_y = component.center[1] + y

            # Per-vertex region lookup for correct fold transform
            v_recipe = region_recipe
            if regions:
                v_region = find_containing_region((local_x, local_y), regions)
                if v_region:
                    v_recipe = get_region_recipe(v_region)

            # Transform the base position using the vertex's region recipe
            base_3d, normal = transform_point_and_normal((local_x, local_y), v_recipe)

            # Apply Z offset along the surface normal
            final_x = base_3d[0] + normal[0] * z
            final_y = base_3d[1] + normal[1] * z
            final_z = base_3d[2] + normal[2] * z

            new_idx = mesh.add_vertex((final_x, final_y, final_z))
            vertex_map[old_idx] = new_idx

        # Copy faces with proper winding, using mapped indices
        for i, face in enumerate(loaded.mesh.faces):
            color = loaded.mesh.colors[i] if i < len(loaded.mesh.colors) else COLOR_MODEL_3D
            # Map old indices to new indices
            mapped_face = [vertex_map[idx] for idx in face]
            if len(mapped_face) == 3:
                if is_back_layer:
                    mesh.add_triangle(mapped_face[0], mapped_face[2], mapped_face[1], color)
                else:
                    mesh.add_triangle(mapped_face[0], mapped_face[1], mapped_face[2], color)
            elif len(mapped_face) == 4:
                if is_back_layer:
                    mesh.add_quad(mapped_face[0], mapped_face[3], mapped_face[2], mapped_face[1], color)
                else:
                    mesh.add_quad(mapped_face[0], mapped_face[1], mapped_face[2], mapped_face[3], color)

        # Return after first successful model load
        return mesh

    return mesh
