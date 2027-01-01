"""Mesh of the stiffeners."""

try:
    from .bend_transform import transform_point_and_normal
    from .planar_subdivision import Region, find_containing_region
    from .triangulation import triangulate_polygon, triangulate_with_holes
    from .mesh_types import Mesh, COLOR_STIFFENER, get_region_recipe
except ImportError:
    from bend_transform import transform_point_and_normal
    from planar_subdivision import Region, find_containing_region
    from triangulation import triangulate_polygon, triangulate_with_holes
    from mesh_types import Mesh, COLOR_STIFFENER, get_region_recipe


def create_stiffener_mesh(
    outline: list[tuple[float, float]],
    stiffener_thickness: float,
    pcb_thickness: float,
    side: str,
    regions: list[Region] = None,
    cutouts: list[list[tuple[float, float]]] = None
) -> Mesh:
    """
    Create a 3D mesh for a stiffener region.

    Stiffeners are rigid areas bonded to the flex PCB that add thickness.
    They are rendered on top or bottom of the PCB.

    Args:
        outline: Stiffener polygon vertices (list of (x, y) tuples)
        stiffener_thickness: Thickness of the stiffener in mm
        pcb_thickness: PCB thickness in mm (to position stiffener)
        side: "top" or "bottom" - which side the stiffener is on
        regions: List of Region objects for region-based transformation
        cutouts: List of hole polygons within the stiffener

    Returns:
        Mesh representing the stiffener
    """
    if len(outline) < 3 or stiffener_thickness <= 0:
        return Mesh()

    mesh = Mesh()

    # Find which region the stiffener is in
    # Try centroid first, then outline vertices if centroid is in a hole
    region_recipe = []

    if regions:
        # Try centroid first
        cx = sum(v[0] for v in outline) / len(outline)
        cy = sum(v[1] for v in outline) / len(outline)
        containing_region = find_containing_region((cx, cy), regions)

        # If centroid is in a hole (board cutout), try outline vertices
        if not containing_region:
            for v in outline:
                containing_region = find_containing_region(v, regions)
                if containing_region:
                    break

        if containing_region:
            region_recipe = get_region_recipe(containing_region)

    # Transform outline vertices to 3D with normals using recipe-based function
    top_vertices_pcb = []
    vertex_normals = []

    for v in outline:
        v3d, normal = transform_point_and_normal(v, region_recipe)
        top_vertices_pcb.append(v3d)
        vertex_normals.append(normal)

    # Calculate stiffener vertices based on side
    # Stiffener sits on top or bottom of the PCB
    if side == "top":
        # Stiffener on top: from PCB top surface to PCB top + stiffener thickness
        stiffener_bottom = top_vertices_pcb  # Same as PCB top
        stiffener_top = []
        for v3d, normal in zip(top_vertices_pcb, vertex_normals):
            stiffener_top.append((
                v3d[0] + normal[0] * stiffener_thickness,
                v3d[1] + normal[1] * stiffener_thickness,
                v3d[2] + normal[2] * stiffener_thickness
            ))
    else:  # bottom
        # Stiffener on bottom: from PCB bottom to PCB bottom - stiffener thickness
        # PCB bottom is top - pcb_thickness along negative normal
        stiffener_top = []
        stiffener_bottom = []
        for v3d, normal in zip(top_vertices_pcb, vertex_normals):
            # PCB bottom surface
            pcb_bottom = (
                v3d[0] - normal[0] * pcb_thickness,
                v3d[1] - normal[1] * pcb_thickness,
                v3d[2] - normal[2] * pcb_thickness
            )
            stiffener_top.append(pcb_bottom)
            # Stiffener bottom (further down)
            stiffener_bottom.append((
                pcb_bottom[0] - normal[0] * stiffener_thickness,
                pcb_bottom[1] - normal[1] * stiffener_thickness,
                pcb_bottom[2] - normal[2] * stiffener_thickness
            ))

    # Add vertices to mesh for outer boundary
    n = len(outline)
    top_indices = [mesh.add_vertex(v) for v in stiffener_top]
    bottom_indices = [mesh.add_vertex(v) for v in stiffener_bottom]

    # Build combined 2D vertex list and corresponding mesh indices
    # for triangulation with holes
    all_2d = list(outline)
    all_top_indices = list(top_indices)
    all_bottom_indices = list(bottom_indices)

    # Process cutouts - transform to 3D and add to mesh
    if cutouts:
        for cutout in cutouts:
            if len(cutout) < 3:
                continue

            cutout_top_indices = []
            cutout_bottom_indices = []

            for v in cutout:
                v3d, normal = transform_point_and_normal(v, region_recipe)

                if side == "top":
                    ct = (
                        v3d[0] + normal[0] * stiffener_thickness,
                        v3d[1] + normal[1] * stiffener_thickness,
                        v3d[2] + normal[2] * stiffener_thickness
                    )
                    cb = v3d  # PCB top surface
                else:  # bottom
                    pcb_bottom = (
                        v3d[0] - normal[0] * pcb_thickness,
                        v3d[1] - normal[1] * pcb_thickness,
                        v3d[2] - normal[2] * pcb_thickness
                    )
                    ct = pcb_bottom
                    cb = (
                        pcb_bottom[0] - normal[0] * stiffener_thickness,
                        pcb_bottom[1] - normal[1] * stiffener_thickness,
                        pcb_bottom[2] - normal[2] * stiffener_thickness
                    )

                ti = mesh.add_vertex(ct)
                bi = mesh.add_vertex(cb)
                cutout_top_indices.append(ti)
                cutout_bottom_indices.append(bi)

            # Add to combined lists for triangulation mapping
            all_2d.extend(cutout)
            all_top_indices.extend(cutout_top_indices)
            all_bottom_indices.extend(cutout_bottom_indices)

            # Create wall faces around the cutout
            # Winding is reversed for inner walls (facing inward)
            nc = len(cutout)
            for i in range(nc):
                j = (i + 1) % nc
                mesh.add_quad(
                    cutout_top_indices[j], cutout_top_indices[i],
                    cutout_bottom_indices[i], cutout_bottom_indices[j],
                    COLOR_STIFFENER
                )

    # Triangulate the stiffener top and bottom faces
    outline_2d = [(v[0], v[1]) for v in outline]

    if cutouts:
        # Use triangulation with holes
        triangles, merged = triangulate_with_holes(outline_2d, cutouts)

        # Map merged vertices back to mesh indices
        merged_top = []
        merged_bottom = []
        for v2d in merged:
            found = False
            for i, av in enumerate(all_2d):
                if abs(av[0] - v2d[0]) < 0.001 and abs(av[1] - v2d[1]) < 0.001:
                    merged_top.append(all_top_indices[i])
                    merged_bottom.append(all_bottom_indices[i])
                    found = True
                    break
            if not found:
                # This shouldn't happen, but handle gracefully
                v3d, normal = transform_point_and_normal(v2d, region_recipe)
                if side == "top":
                    ct = (v3d[0] + normal[0] * stiffener_thickness,
                          v3d[1] + normal[1] * stiffener_thickness,
                          v3d[2] + normal[2] * stiffener_thickness)
                    cb = v3d
                else:
                    pcb_bottom = (v3d[0] - normal[0] * pcb_thickness,
                                  v3d[1] - normal[1] * pcb_thickness,
                                  v3d[2] - normal[2] * pcb_thickness)
                    ct = pcb_bottom
                    cb = (pcb_bottom[0] - normal[0] * stiffener_thickness,
                          pcb_bottom[1] - normal[1] * stiffener_thickness,
                          pcb_bottom[2] - normal[2] * stiffener_thickness)
                merged_top.append(mesh.add_vertex(ct))
                merged_bottom.append(mesh.add_vertex(cb))

        # Top face
        for tri in triangles:
            mesh.add_triangle(merged_top[tri[0]], merged_top[tri[1]], merged_top[tri[2]], COLOR_STIFFENER)

        # Bottom face (reversed winding)
        for tri in triangles:
            mesh.add_triangle(merged_bottom[tri[0]], merged_bottom[tri[2]], merged_bottom[tri[1]], COLOR_STIFFENER)
    else:
        # No cutouts - simple triangulation
        triangles = triangulate_polygon(outline_2d)

        # Top face
        for tri in triangles:
            mesh.add_triangle(top_indices[tri[0]], top_indices[tri[1]], top_indices[tri[2]], COLOR_STIFFENER)

        # Bottom face (reversed winding)
        for tri in triangles:
            mesh.add_triangle(bottom_indices[tri[0]], bottom_indices[tri[2]], bottom_indices[tri[1]], COLOR_STIFFENER)

    # Side faces (outer boundary)
    for i in range(n):
        j = (i + 1) % n
        mesh.add_quad(
            top_indices[i], top_indices[j],
            bottom_indices[j], bottom_indices[i],
            COLOR_STIFFENER
        )

    return mesh
