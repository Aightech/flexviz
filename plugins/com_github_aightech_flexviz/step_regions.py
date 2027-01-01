"""Turns one flat or bent board region into a STEP solid."""

import math

try:
    from .vectors import _normalize, _cross, _sub, _add, _scale, _dot
    from .bend_transform import (
        transform_point, compute_normal, _rotation_matrix_around_axis, _apply_rotation,
        _multiply_matrices, recipe_from_region,
    )
except ImportError:
    from vectors import _normalize, _cross, _sub, _add, _scale, _dot
    from bend_transform import (
        transform_point, compute_normal, _rotation_matrix_around_axis, _apply_rotation,
        _multiply_matrices, recipe_from_region,
    )

try:
    from .outline_arcs import TaggedEdge, _recover_arcs, _sample_arc_2d
except ImportError:
    from outline_arcs import TaggedEdge, _recover_arcs, _sample_arc_2d


def _recipe_with_fold_defs(recipe):
    """Convert a region fold_recipe to use FoldDefinitions. Delegates to bend_transform.recipe_from_region."""
    # Create a minimal object with fold_recipe attribute for the canonical function
    class _Holder:
        fold_recipe = recipe
    return recipe_from_region(_Holder())


def _transform_polygon_3d(polygon_2d, recipe):
    """Transform a 2D polygon to 3D using a fold recipe."""
    return [transform_point(p, recipe) for p in polygon_2d]


def _transform_tagged_edges_3d(tagged_edges_2d, recipe, face_normal):
    """Transform 2D tagged edges to 3D edge dicts for StepWriter.

    For arcs, also transforms center and computes axis/ref_dir.
    Applies coplanar snapping to eliminate floating-point drift.

    Args:
        tagged_edges_2d: list of TaggedEdge (2D)
        recipe: fold recipe for 3D transformation
        face_normal: 3D face normal (used as cylinder axis for arcs)

    Returns:
        list of edge dicts suitable for StepWriter._make_mixed_loop
    """
    n = _normalize(face_normal)

    # First pass: transform all points to 3D
    raw_points = []
    for edge in tagged_edges_2d:
        raw_points.append(transform_point(edge.start, recipe))
    # Snap line endpoints to plane (arc endpoints stay on the arc)
    snapped = _snap_to_plane(raw_points, n)

    result = []
    for i, edge in enumerate(tagged_edges_2d):
        start_3d = snapped[i]
        end_3d = snapped[(i + 1) % len(snapped)]

        if edge.type == 'arc' and edge.center is not None:
            center_3d = transform_point(edge.center, recipe)
            # Snap center to same plane
            count = len(snapped)
            cx = sum(v[0] for v in snapped) / count
            cy = sum(v[1] for v in snapped) / count
            cz = sum(v[2] for v in snapped) / count
            plane_center = (cx, cy, cz)
            diff = _sub(center_3d, plane_center)
            dist = _dot(diff, n)
            center_3d = _sub(center_3d, _scale(n, dist))

            ref_dir = _normalize(_sub(start_3d, center_3d))
            result.append({
                'type': 'arc',
                'start': start_3d,
                'end': end_3d,
                'center': center_3d,
                'axis': n,
                'ref_dir': ref_dir,
                'radius': edge.radius,
                'ccw': edge.ccw,
            })
        else:
            result.append({
                'type': 'line',
                'start': start_3d,
                'end': end_3d,
            })
    return result


def _transform_tagged_edges_3d_bend(tagged_edges_2d, recipe, n_arc_samples=32):
    """Transform 2D tagged edges to 3D edge dicts for bend zone regions.

    For arcs, samples the arc in 2D and transforms each sample point
    through the full fold recipe, producing a B-spline edge dict.
    For lines, transforms start and end points normally.

    Args:
        tagged_edges_2d: list of TaggedEdge (2D)
        recipe: fold recipe for 3D transformation
        n_arc_samples: number of sample points for arc curves

    Returns:
        list of edge dicts suitable for StepWriter._make_mixed_loop
        (types: "line" or "bspline")
    """
    result = []
    for edge in tagged_edges_2d:
        start_3d = transform_point(edge.start, recipe)
        end_3d = transform_point(edge.end, recipe)

        if edge.type == 'arc' and edge.center is not None:
            # Sample the arc at many 2D points, then transform each to 3D
            pts_2d = _sample_arc_2d(
                edge.start, edge.end, edge.center, edge.radius,
                edge.ccw, n_arc_samples
            )
            pts_3d = [transform_point(p, recipe) for p in pts_2d]
            # Ensure start/end match the vertex-snapped positions
            pts_3d[0] = start_3d
            pts_3d[-1] = end_3d
            result.append({
                'type': 'bspline',
                'start': start_3d,
                'end': end_3d,
                'sample_points': pts_3d,
            })
        else:
            result.append({
                'type': 'line',
                'start': start_3d,
                'end': end_3d,
            })
    return result


def _compute_region_normal(region, recipe):
    """Compute the surface normal for a region."""
    if region.representative_point:
        return compute_normal(region.representative_point, recipe)
    # Fallback: use centroid
    if region.outline:
        n = len(region.outline)
        cx = sum(p[0] for p in region.outline) / n
        cy = sum(p[1] for p in region.outline) / n
        return compute_normal((cx, cy), recipe)
    return (0.0, 0.0, 1.0)


def _is_bend_region(recipe):
    """Check if the last entry in the recipe is IN_ZONE (bend region)."""
    if not recipe:
        return False
    last_entry = recipe[-1]
    return last_entry[1] == "IN_ZONE"


def _build_bend_region_solid(writer, region, recipe_with_defs, thickness,
                             original_segments=None):
    """
    Build a cylindrical solid for a bend zone region.

    For a bend region, the last recipe entry is IN_ZONE. We compute the
    cylinder geometry from the fold definition and region outline.

    When original_segments are provided and arcs are found, arc edges in the
    outline are exported as B-spline curves (sampled and transformed to 3D).
    """
    fold_def = None
    entered_from_back = False
    for entry in reversed(recipe_with_defs):
        if entry[1] == "IN_ZONE":
            fold_def = entry[0]
            entered_from_back = entry[2] if len(entry) > 2 else False
            break

    if fold_def is None:
        # Fallback to flat
        return _build_flat_region_solid(writer, region, recipe_with_defs, thickness)

    # The recipe up to (but not including) the last IN_ZONE entry gives us
    # the cumulative transformation before entering the bend zone.
    prior_recipe = recipe_with_defs[:-1]

    hw = fold_def.zone_width / 2
    R = fold_def.radius

    # Find the min/max perpendicular distances of region vertices from fold center
    perp_dists = []
    along_dists = []
    for p in region.outline:
        dx = p[0] - fold_def.center[0]
        dy = p[1] - fold_def.center[1]
        perp = dx * fold_def.perp[0] + dy * fold_def.perp[1]
        along = dx * fold_def.axis[0] + dy * fold_def.axis[1]
        perp_dists.append(perp)
        along_dists.append(along)

    perp_min = min(perp_dists)
    perp_max = max(perp_dists)
    along_min = min(along_dists)
    along_max = max(along_dists)

    # Arc fractions — the physical cylinder is the same regardless of entry
    # direction, so we always use the raw perpendicular distances.
    dist_into_zone_min = max(0, perp_min + hw)
    dist_into_zone_max = min(fold_def.zone_width, perp_max + hw)
    frac_min = dist_into_zone_min / fold_def.zone_width if fold_def.zone_width > 0 else 0
    frac_max = dist_into_zone_max / fold_def.zone_width if fold_def.zone_width > 0 else 0
    # Always use positive theta: the cyl_axis negation already handles
    # the sweep direction for positive angles. For negative angles the
    # physical sweep is opposite, but abs(angle) with the same negated axis
    # produces the correct geometry (tangent goes in the right direction).
    theta_min = frac_min * abs(fold_def.angle)
    theta_max = frac_max * abs(fold_def.angle)

    # Track cumulative rotation through prior recipe (for 3D directions).
    # We do NOT track the origin here — instead we derive fold_center_3d
    # from transform_point on a reference point that avoids edge cases.
    rot = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    for entry in prior_recipe:
        f = entry[0]
        c = entry[1]
        back = entry[2] if len(entry) > 2 else False
        if c == "AFTER":
            f_axis_3d = _apply_rotation(rot, (f.axis[0], f.axis[1], 0.0))
            rotation_angle = -f.angle if back else f.angle
            fold_rot = _rotation_matrix_around_axis(f_axis_3d, rotation_angle)
            rot = _multiply_matrices(fold_rot, rot)

    fold_axis_3d = _apply_rotation(rot, (fold_def.axis[0], fold_def.axis[1], 0.0))
    fold_perp_3d = _apply_rotation(rot, (fold_def.perp[0], fold_def.perp[1], 0.0))
    up_3d = _apply_rotation(rot, (0.0, 0.0, 1.0))

    # Derive fold_center_3d from a reference point on the +hw boundary.
    # Using the +hw boundary avoids a parallel-fold edge case: when two folds
    # share the same perpendicular line (e.g., y=8 on both bars of an H-shape),
    # the fold center (perp=0 from the other fold) gives negative excess in
    # transform_point's AFTER step, producing wrong results. The +hw boundary
    # has excess=0 (exactly at the zone edge), which is handled correctly.
    ref_2d = (fold_def.center[0] + hw * fold_def.perp[0],
              fold_def.center[1] + hw * fold_def.perp[1])
    ref_3d = transform_point(ref_2d, prior_recipe)
    fold_center_3d = _sub(ref_3d, _scale(fold_perp_3d, hw))

    sign_angle = 1.0 if fold_def.angle >= 0 else -1.0

    # For back entry, the BFS enters from the +hw side. The cylinder's
    # entry surface is at +hw and it sweeps toward -hw. This reverses the
    # cylinder axis direction (tangent = -perp instead of +perp).
    if entered_from_back:
        surface_entry_3d = _add(fold_center_3d, _scale(fold_perp_3d, hw))
    else:
        surface_entry_3d = _sub(fold_center_3d, _scale(fold_perp_3d, hw))

    # Rotation center is displaced from entry surface by R * up_3d
    cyl_origin_3d = _add(surface_entry_3d, _scale(up_3d, sign_angle * R))

    # cyl_ref points FROM rotation center TO entry surface (theta=0)
    cyl_ref = _normalize(_scale(up_3d, -sign_angle))

    # Cylinder axis: for back entry, negate to reverse the sweep direction
    axis_sign = -sign_angle if entered_from_back else sign_angle
    cyl_axis = _normalize(_scale(fold_axis_3d, axis_sign))

    # For back entry, theta range is reversed: perp=-hw maps to theta=|angle|
    # in the original parametrization, but to theta_step=0 on the back-entry
    # cylinder. So theta_step = |angle| - theta_original.
    if entered_from_back:
        theta_min = abs(fold_def.angle) - frac_max * abs(fold_def.angle)
        theta_max = abs(fold_def.angle) - frac_min * abs(fold_def.angle)
    else:
        theta_min = frac_min * abs(fold_def.angle)
        theta_max = frac_max * abs(fold_def.angle)

    # Inner/outer radius depends on angle sign (which side the center is on)
    if sign_angle >= 0:
        inner_radius = R
        outer_radius = R + thickness
    else:
        inner_radius = R - thickness
        outer_radius = R

    # Along values in fold_axis direction; project onto cyl_axis
    if axis_sign >= 0:
        along_min_cyl = along_min
        along_max_cyl = along_max
    else:
        along_min_cyl = -along_max
        along_max_cyl = -along_min

    # _cyl_point: center + along*cyl_axis + r*(cos(theta)*cyl_ref + sin(theta)*tangent)
    # where tangent = cross(cyl_axis, cyl_ref) now points in the fold_perp direction
    def _cyl_point(along, theta, radius):
        tangent = _normalize(_cross(cyl_axis, cyl_ref))
        return _add(
            _add(cyl_origin_3d, _scale(cyl_axis, along)),
            _add(_scale(cyl_ref, radius * math.cos(theta)),
                 _scale(tangent, radius * math.sin(theta)))
        )

    # Check for arcs in the bend region outline
    tagged_edges = None
    has_arcs = False
    if original_segments:
        tagged_edges = _recover_arcs(region.outline, original_segments)
        has_arcs = any(e.type == 'arc' for e in tagged_edges)

    if has_arcs and tagged_edges is not None:
        # Mixed-edge path: arcs become B-splines through the fold recipe
        inner_edges_3d = _transform_tagged_edges_3d_bend(
            tagged_edges, recipe_with_defs, n_arc_samples=32
        )

        # Offset for outer (bottom) surface
        # For the outer surface, we transform at a z-offset = -thickness
        # In practice, we compute outer edges by offsetting inner edges
        # along the radial direction (away from cyl_origin)
        outer_edges_3d = []
        for edge in inner_edges_3d:
            oe = dict(edge)
            if edge['type'] == 'bspline':
                # Offset each sample point radially outward by thickness
                out_pts = []
                for pt in edge['sample_points']:
                    # Project onto cylinder axis to find the axial component
                    diff = _sub(pt, cyl_origin_3d)
                    along_ax = _dot(diff, cyl_axis)
                    axial_pt = _add(cyl_origin_3d, _scale(cyl_axis, along_ax))
                    radial = _sub(pt, axial_pt)
                    radial_len = math.sqrt(_dot(radial, radial))
                    if radial_len > 1e-12:
                        radial_dir = _normalize(radial)
                        out_pts.append(_add(pt, _scale(radial_dir, thickness)))
                    else:
                        out_pts.append(pt)
                oe['start'] = out_pts[0]
                oe['end'] = out_pts[-1]
                oe['sample_points'] = out_pts
            else:
                # Line edge: offset start and end radially
                for key in ('start', 'end'):
                    pt = edge[key]
                    diff = _sub(pt, cyl_origin_3d)
                    along_ax = _dot(diff, cyl_axis)
                    axial_pt = _add(cyl_origin_3d, _scale(cyl_axis, along_ax))
                    radial = _sub(pt, axial_pt)
                    radial_len = math.sqrt(_dot(radial, radial))
                    if radial_len > 1e-12:
                        radial_dir = _normalize(radial)
                        oe[key] = _add(pt, _scale(radial_dir, thickness))
                    else:
                        oe[key] = pt
            outer_edges_3d.append(oe)

        # Build inner face on cylindrical surface
        inner_face = writer.add_cylindrical_face_mixed(
            cyl_origin_3d, cyl_axis, cyl_ref, inner_radius,
            inner_edges_3d, face_same_sense=False
        )

        # Build outer face (reversed winding) on outer cylindrical surface
        outer_edges_reversed = []
        for e in reversed(outer_edges_3d):
            re_e = dict(e)
            re_e['start'] = e['end']
            re_e['end'] = e['start']
            if e['type'] == 'bspline':
                re_e['sample_points'] = list(reversed(e['sample_points']))
            outer_edges_reversed.append(re_e)

        outer_face = writer.add_cylindrical_face_mixed(
            cyl_origin_3d, cyl_axis, cyl_ref, outer_radius,
            outer_edges_reversed, face_same_sense=True
        )

        # Build side faces connecting inner and outer boundaries
        side_face_ids = writer._build_side_faces_mixed(
            inner_edges_3d, outer_edges_3d,
            _normalize(up_3d)
        )

        all_faces = [inner_face, outer_face] + side_face_ids
        shell_id = writer.closed_shell(all_faces)
        return writer.manifold_solid_brep(shell_id)

    # Default rectangular patch path (no arcs)
    # Inner surface (PCB top, at radius R from rotation center)
    inner_corners = [
        _cyl_point(along_min_cyl, theta_min, inner_radius),
        _cyl_point(along_min_cyl, theta_max, inner_radius),
        _cyl_point(along_max_cyl, theta_max, inner_radius),
        _cyl_point(along_max_cyl, theta_min, inner_radius),
    ]

    # Outer surface (PCB bottom, at radius R + thickness)
    outer_corners = [
        _cyl_point(along_min_cyl, theta_min, outer_radius),
        _cyl_point(along_min_cyl, theta_max, outer_radius),
        _cyl_point(along_max_cyl, theta_max, outer_radius),
        _cyl_point(along_max_cyl, theta_min, outer_radius),
    ]

    return writer.build_bend_solid(
        inner_corners, outer_corners,
        cyl_origin_3d, cyl_axis, cyl_ref,
        inner_radius, outer_radius,
        end_cap_pairs=None
    )


def _snap_to_plane(vertices_3d, normal):
    """Snap 3D vertices to a best-fit plane to eliminate floating-point drift.

    Uses the centroid and normal to define the plane, then projects all points onto it.
    """
    if not vertices_3d or len(vertices_3d) < 3:
        return vertices_3d

    n = _normalize(normal)
    # Compute centroid
    count = len(vertices_3d)
    cx = sum(v[0] for v in vertices_3d) / count
    cy = sum(v[1] for v in vertices_3d) / count
    cz = sum(v[2] for v in vertices_3d) / count
    center = (cx, cy, cz)

    # Project each vertex onto the plane defined by (center, n)
    result = []
    for v in vertices_3d:
        diff = _sub(v, center)
        dist = _dot(diff, n)
        projected = _sub(v, _scale(n, dist))
        result.append(projected)
    return result


def _build_flat_region_solid(writer, region, recipe_with_defs, thickness,
                             original_segments=None, circle_cutouts=None,
                             drill_holes=None):
    """Build a flat extruded solid for a region.

    When original_segments are provided, recovers arc info for exact geometry.
    Returns MANIFOLD_SOLID_BREP entity ID.
    """
    normal = _compute_region_normal(region, recipe_with_defs)

    # Try mixed (exact arc) path if original segment info is available
    if original_segments:
        tagged_edges = _recover_arcs(region.outline, original_segments)
        has_arcs = any(e.type == 'arc' for e in tagged_edges)

        if has_arcs:
            top_edges_3d = _transform_tagged_edges_3d(tagged_edges, recipe_with_defs, normal)

            # Holes stay as tessellated polygons (no circle hole recovery for now)
            hole_data = None
            if region.holes:
                hole_data = []
                for hole in region.holes:
                    n_h = len(hole)
                    hole_edges_2d = [TaggedEdge(type="line", start=hole[k],
                                                end=hole[(k+1) % n_h])
                                     for k in range(n_h)]
                    hole_edges_3d = _transform_tagged_edges_3d(
                        hole_edges_2d, recipe_with_defs, normal)
                    hole_data.append(('polygon', hole_edges_3d))

            return writer.build_flat_solid_mixed(
                top_edges_3d, normal, thickness,
                hole_data=hole_data
            )

    # Fallback: all-line path (original behavior)
    outline_3d = _snap_to_plane(
        _transform_polygon_3d(region.outline, recipe_with_defs), normal
    )
    holes_3d = [_snap_to_plane(_transform_polygon_3d(h, recipe_with_defs), normal)
                for h in region.holes]
    return writer.build_flat_solid(outline_3d, holes_3d if holes_3d else None, normal, thickness)
