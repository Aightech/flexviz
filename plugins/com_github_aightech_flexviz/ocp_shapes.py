"""OpenCASCADE wires, faces and one solid per board region. Needs build123d."""

import math

from build123d import Edge, Wire, Face, Solid, Vector

try:
    from .ocp_compat import (
        BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire,
        BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol, GeomAPI_PointsToBSpline, gp_Ax1, gp_Dir,
        gp_Pnt, gp_Vec, PointArray1,
    )
except ImportError:
    from ocp_compat import (
        BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire,
        BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol, GeomAPI_PointsToBSpline, gp_Ax1, gp_Dir,
        gp_Pnt, gp_Vec, PointArray1,
    )

try:
    from .bend_transform import (
        transform_point, _rotation_matrix_around_axis, _apply_rotation, _multiply_matrices,
    )
    from .planar_subdivision import find_containing_region
    from .outline_arcs import _recover_arcs, TaggedEdge
    from .step_regions import _compute_region_normal, _recipe_with_fold_defs, _snap_to_plane
    from .vectors import _normalize, _cross, _sub, _add, _scale, _dot
except ImportError:
    from bend_transform import (
        transform_point, _rotation_matrix_around_axis, _apply_rotation, _multiply_matrices,
    )
    from planar_subdivision import find_containing_region
    from outline_arcs import _recover_arcs, TaggedEdge
    from step_regions import _compute_region_normal, _recipe_with_fold_defs, _snap_to_plane
    from vectors import _normalize, _cross, _sub, _add, _scale, _dot


# =====================================================================
# Helpers: OCP wrappers
# =====================================================================

def _vec(pt):
    """Tuple → build123d Vector."""
    return Vector(pt[0], pt[1], pt[2])


def _make_wire(edges) -> "Wire":
    """Build a Wire from edges using OCP's tolerant wire builder."""
    builder = BRepBuilderAPI_MakeWire()
    for e in edges:
        builder.Add(e.wrapped)
    builder.Build()
    return Wire(builder.Wire())


def _make_face(outer_wire, hole_wires=None) -> "Face":
    """Create a Face from an outer Wire and optional hole Wires (OCP)."""
    maker = BRepBuilderAPI_MakeFace(outer_wire.wrapped)
    if hole_wires:
        for hw in hole_wires:
            maker.Add(hw.wrapped)
    maker.Build()
    if not maker.IsDone():
        return None
    face_shape = maker.Face()
    if face_shape.IsNull():
        return None
    return Face(face_shape)


def _extrude_face(face: "Face", direction: tuple) -> "Solid":
    """Extrude a Face into a Solid along *direction* (x,y,z)."""
    prism = BRepPrimAPI_MakePrism(
        face.wrapped,
        gp_Vec(direction[0], direction[1], direction[2]),
    )
    prism.Build()
    return Solid(prism.Shape())


def _revolve_face(face: "Face", axis_origin: tuple, axis_dir: tuple,
                  angle_rad: float) -> "Solid":
    """Revolve a Face around an axis by *angle_rad* radians."""
    ax = gp_Ax1(
        gp_Pnt(axis_origin[0], axis_origin[1], axis_origin[2]),
        gp_Dir(axis_dir[0], axis_dir[1], axis_dir[2]),
    )
    revol = BRepPrimAPI_MakeRevol(face.wrapped, ax, angle_rad)
    revol.Build()
    return Solid(revol.Shape())


# =====================================================================
# Wire construction from tagged edges
# =====================================================================

def _arc_midpoint_2d(start, end, center, radius, ccw):
    """Compute the midpoint of a 2D circular arc."""
    cx, cy = center
    a_start = math.atan2(start[1] - cy, start[0] - cx)
    a_end = math.atan2(end[1] - cy, end[0] - cx)
    if ccw:
        sweep = a_end - a_start
        if sweep <= 0:
            sweep += 2 * math.pi
    else:
        sweep = a_end - a_start
        if sweep >= 0:
            sweep -= 2 * math.pi
    a_mid = a_start + sweep / 2
    return (cx + radius * math.cos(a_mid), cy + radius * math.sin(a_mid))


def _snap_pt_to_arc_2d(pt, center, radius):
    """Project a 2D point onto a circle (closest point on circle)."""
    dx = pt[0] - center[0]
    dy = pt[1] - center[1]
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 1e-10:
        return (center[0] + radius, center[1])
    return (center[0] + dx / dist * radius,
            center[1] + dy / dist * radius)


def _arc_snapped_2d(te):
    """Return (start, mid, end) 2D points for a TaggedEdge arc,
    with start/end projected onto the arc circle for exact radius."""
    s = _snap_pt_to_arc_2d(te.start, te.center, te.radius)
    e = _snap_pt_to_arc_2d(te.end, te.center, te.radius)
    m = _arc_midpoint_2d(s, e, te.center, te.radius, te.ccw)
    return s, m, e


# --- arc edge construction (shared by faces and side walls) ----------

# Outline vertices produced by arc polygonisation land on the arc circle to
# within float noise; vertices produced by cutting an arc at a fold boundary
# land on the chord instead, typically 10..100 um off.  1e-6 mm separates
# the two cleanly.
_ARC_ON_CIRCLE_TOL = 1e-6


def _arc_endpoints_on_circle(te, tol=_ARC_ON_CIRCLE_TOL):
    """True when both endpoints of an arc TaggedEdge lie on its own circle."""
    cx, cy = te.center
    for pt in (te.start, te.end):
        if abs(math.hypot(pt[0] - cx, pt[1] - cy) - te.radius) > tol:
            return False
    return True


def _arc_start_and_sweep(te):
    """Return ``(start_angle, signed_sweep)`` in radians for an arc edge."""
    cx, cy = te.center
    s2d = _snap_pt_to_arc_2d(te.start, te.center, te.radius)
    e2d = _snap_pt_to_arc_2d(te.end, te.center, te.radius)
    a_s = math.atan2(s2d[1] - cy, s2d[0] - cx)
    sweep = math.atan2(e2d[1] - cy, e2d[0] - cx) - a_s
    if te.ccw:
        if sweep <= 0:
            sweep += 2 * math.pi
    elif sweep >= 0:
        sweep -= 2 * math.pi
    return a_s, sweep


def _arc_edge_3d(te, transform_fn, normal, start_3d=None, end_3d=None):
    """Build the 3D edge for an arc TaggedEdge, or *None* if that fails.

    Endpoints still on the arc circle give an exact circular arc, which STEP
    writes as a CIRCLE and which extrudes into a CYLINDRICAL_SURFACE side
    face.  When a fold boundary has cut the arc, its endpoint sits on the
    chord: snapping it back onto the circle would open a gap against the
    adjoining bend face, so those keep the B-spline through densified
    on-circle points with the original endpoints pinned.
    """
    n = _normalize(normal)
    if start_3d is None:
        start_3d = transform_fn(te.start)
    if end_3d is None:
        end_3d = transform_fn(te.end)

    def _three_point_arc():
        mid_2d = _arc_midpoint_2d(
            te.start, te.end, te.center, te.radius, te.ccw)
        pts = _snap_to_plane([start_3d, transform_fn(mid_2d), end_3d], n)
        try:
            return Edge.make_three_point_arc(
                _vec(pts[0]), _vec(pts[1]), _vec(pts[2]))
        except Exception:
            return None

    if _arc_endpoints_on_circle(te):
        edge = _three_point_arc()
        if edge is not None:
            return edge

    a_s, sweep = _arc_start_and_sweep(te)
    cx, cy = te.center
    n_pts = max(3, int(abs(sweep) * te.radius / 0.3) + 1)
    pts_3d = [start_3d]
    for k in range(1, n_pts - 1):
        angle = a_s + sweep * (k / (n_pts - 1))
        pts_3d.append(transform_fn((cx + te.radius * math.cos(angle),
                                    cy + te.radius * math.sin(angle))))
    pts_3d.append(end_3d)
    snapped = _snap_to_plane(pts_3d, n)

    try:
        arr = PointArray1(1, len(snapped))
        for k, pt in enumerate(snapped):
            arr.SetValue(k + 1, gp_Pnt(pt[0], pt[1], pt[2]))
        bsp = GeomAPI_PointsToBSpline(arr, 3, 8)
        if bsp.IsDone():
            emk = BRepBuilderAPI_MakeEdge(bsp.Curve())
            emk.Build()
            if emk.IsDone():
                return Edge(emk.Shape())
    except Exception:
        pass

    return _three_point_arc()


def _make_3d_wire(tagged_edges, recipe, normal):
    """
    Create a 3D Wire from tagged 2D edges.

    Arc edges are built as B-spline curves through densified points ON
    the arc circle, with the first/last points at the original (possibly
    chord-displaced) vertex positions.  This gives correct arc shape in
    the middle with smooth transition to adjacent line edges — no gaps.
    """
    n = _normalize(normal)
    edges: list = []

    for te in tagged_edges:
        start_3d = transform_point(te.start, recipe)
        end_3d = transform_point(te.end, recipe)

        d = _sub(end_3d, start_3d)
        if math.sqrt(_dot(d, d)) < 1e-9:
            continue

        if te.type == "arc" and te.center is not None:
            arc_edge = _arc_edge_3d(
                te, lambda p: transform_point(p, recipe), n,
                start_3d=start_3d, end_3d=end_3d)
            if arc_edge is not None:
                edges.append(arc_edge)
                continue

        edges.append(Edge.make_line(_vec(start_3d), _vec(end_3d)))

    if not edges:
        return None
    return _make_wire(edges)


def _make_polygon_wire_3d(vertices_2d, recipe):
    """Create a 3D Wire of all-line edges from a 2D polygon."""
    pts_3d = [transform_point(v, recipe) for v in vertices_2d]
    edges: list = []
    n = len(pts_3d)
    for i in range(n):
        p1 = pts_3d[i]
        p2 = pts_3d[(i + 1) % n]
        d = _sub(p2, p1)
        if math.sqrt(_dot(d, d)) < 1e-9:
            continue
        edges.append(Edge.make_line(_vec(p1), _vec(p2)))
    if not edges:
        return None
    return _make_wire(edges)


def _match_circle_hole(hole_verts, circle_holes, tolerance=0.1):
    """Check if a polygon hole matches a known circle cutout/drill.

    Returns (cx, cy, radius) if matched, else None.
    """
    if len(hole_verts) < 4 or not circle_holes:
        return None
    # Compute centroid and average radius from vertices
    n = len(hole_verts)
    cx = sum(p[0] for p in hole_verts) / n
    cy = sum(p[1] for p in hole_verts) / n
    dists = [math.sqrt((p[0]-cx)**2 + (p[1]-cy)**2) for p in hole_verts]
    avg_r = sum(dists) / len(dists)
    max_dev = max(abs(d - avg_r) for d in dists)
    # Only match if vertices are roughly circular
    if max_dev > avg_r * 0.15:
        return None
    # Find matching circle
    for ccx, ccy, cr in circle_holes:
        if abs(ccx - cx) < tolerance and abs(ccy - cy) < tolerance and abs(cr - avg_r) < tolerance:
            return (ccx, ccy, cr)
    return None


def _make_circle_wire_3d(center_2d, radius, recipe, normal):
    """Create an exact 3D circle wire from a 2D center + radius.

    The circle is constructed as two semicircular arcs in the
    transformed 3D plane.
    """
    n = _normalize(normal)
    # Two points on the circle (along a direction in the plane)
    p_east_2d = (center_2d[0] + radius, center_2d[1])
    p_west_2d = (center_2d[0] - radius, center_2d[1])
    p_north_2d = (center_2d[0], center_2d[1] + radius)
    p_south_2d = (center_2d[0], center_2d[1] - radius)

    pe = transform_point(p_east_2d, recipe)
    pw = transform_point(p_west_2d, recipe)
    pn = transform_point(p_north_2d, recipe)
    ps = transform_point(p_south_2d, recipe)

    # Snap to plane
    pts = _snap_to_plane([pe, pn, pw, ps], n)
    pe, pn, pw, ps = pts

    try:
        arc1 = Edge.make_three_point_arc(_vec(pe), _vec(pn), _vec(pw))
        arc2 = Edge.make_three_point_arc(_vec(pw), _vec(ps), _vec(pe))
        return _make_wire([arc1, arc2])
    except Exception:
        return None


# =====================================================================
# Flat region solid
# =====================================================================

def _build_flat_solid_ocp(region, recipe_defs, thickness, original_segments,
                          circle_holes=None):
    """
    Build an extruded solid for a flat (non-bend) region.

    Arc edges from the original board outline are preserved as exact
    circular arcs.  Circle cutouts / drill holes are exact circles.
    """
    normal = _compute_region_normal(region, recipe_defs)
    n = _normalize(normal)

    # Recover arc info for outer boundary
    if original_segments:
        tagged_edges = _recover_arcs(region.outline, original_segments)
    else:
        nv = len(region.outline)
        tagged_edges = [
            TaggedEdge(type="line",
                       start=region.outline[i],
                       end=region.outline[(i + 1) % nv])
            for i in range(nv)
        ]

    outer_wire = _make_3d_wire(tagged_edges, recipe_defs, normal)
    if outer_wire is None:
        return None

    # Hole wires — try exact circles first, then arc recovery, then lines
    hole_wires: list = []
    for hole in region.holes:
        hw = None
        # 1) Try matching to a known circle cutout / drill hole
        if circle_holes:
            match = _match_circle_hole(hole, circle_holes)
            if match:
                cx, cy, r = match
                hw = _make_circle_wire_3d((cx, cy), r, recipe_defs, normal)

        # 2) Try arc recovery from original cutout segments
        if hw is None and original_segments:
            hole_tagged = _recover_arcs(hole, original_segments)
            if any(e.type == "arc" for e in hole_tagged):
                # Reverse winding for CW hole
                rev = list(reversed(hole_tagged))
                rev_tagged = [
                    TaggedEdge(type=e.type, start=e.end, end=e.start,
                               center=e.center, radius=e.radius,
                               ccw=(not e.ccw) if e.type == "arc" else e.ccw)
                    for e in rev
                ]
                hw = _make_3d_wire(rev_tagged, recipe_defs, normal)

        # 3) Fallback: all-line polygon (reversed for CW)
        if hw is None:
            hw = _make_polygon_wire_3d(list(reversed(hole)), recipe_defs)

        if hw is not None:
            hole_wires.append(hw)

    face = _make_face(outer_wire, hole_wires)
    if face is None:
        return None

    # Extrude along -normal by thickness
    direction = (-n[0] * thickness, -n[1] * thickness, -n[2] * thickness)
    return _extrude_face(face, direction)


# =====================================================================
# Bend region solid  (revolve)
# =====================================================================

def _build_bend_solid_ocp(region, recipe_defs, thickness, original_segments):
    """
    Build a cylindrical solid for a bend zone via revolve.

    The cross-section profile is constructed at theta_min in the
    (cyl_axis × radial) plane, then revolved around the cylinder axis
    by the sweep angle.  Straight profile edges produce exact cylindrical
    surfaces; arc profile edges produce exact toroidal surfaces.
    """
    # --- extract fold definition ----------------------------------------
    fold_def = None
    entered_from_back = False
    for entry in reversed(recipe_defs):
        if entry[1] == "IN_ZONE":
            fold_def = entry[0]
            entered_from_back = entry[2] if len(entry) > 2 else False
            break

    if fold_def is None:
        return _build_flat_solid_ocp(
            region, recipe_defs, thickness, original_segments)

    prior_recipe = recipe_defs[:-1]
    hw = fold_def.zone_width / 2
    R = fold_def.radius
    # --- perp / along extents ------------------------------------------
    perp_dists = []
    along_dists = []
    for p in region.outline:
        dx = p[0] - fold_def.center[0]
        dy = p[1] - fold_def.center[1]
        perp_dists.append(dx * fold_def.perp[0] + dy * fold_def.perp[1])
        along_dists.append(dx * fold_def.axis[0] + dy * fold_def.axis[1])

    perp_min, perp_max = min(perp_dists), max(perp_dists)
    along_min, along_max = min(along_dists), max(along_dists)

    # --- theta range ---------------------------------------------------
    # Compute raw fractions first (same regardless of entry direction).
    # The axis_sign negation already handles the sweep direction for
    # back entry — theta reversal is applied *after* axis setup.
    zw = fold_def.zone_width
    frac_min = max(0, perp_min + hw) / zw if zw > 0 else 0
    frac_max = min(zw, perp_max + hw) / zw if zw > 0 else 0

    sign_angle = 1.0 if fold_def.angle >= 0 else -1.0

    # --- 3-D cylinder parameters (same logic as step_export.py) --------
    rot = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    for entry in prior_recipe:
        f, c = entry[0], entry[1]
        back = entry[2] if len(entry) > 2 else False
        if c == "AFTER":
            f_ax = _apply_rotation(rot, (f.axis[0], f.axis[1], 0.0))
            ra = -f.angle if back else f.angle
            rot = _multiply_matrices(
                _rotation_matrix_around_axis(f_ax, ra), rot)

    fold_axis_3d = _apply_rotation(rot, (fold_def.axis[0], fold_def.axis[1], 0.0))
    fold_perp_3d = _apply_rotation(rot, (fold_def.perp[0], fold_def.perp[1], 0.0))
    up_3d = _apply_rotation(rot, (0.0, 0.0, 1.0))

    ref_2d = (fold_def.center[0] + hw * fold_def.perp[0],
              fold_def.center[1] + hw * fold_def.perp[1])
    ref_3d = transform_point(ref_2d, prior_recipe)
    fold_center_3d = _sub(ref_3d, _scale(fold_perp_3d, hw))

    if entered_from_back:
        entry_3d = _add(fold_center_3d, _scale(fold_perp_3d, hw))
    else:
        entry_3d = _sub(fold_center_3d, _scale(fold_perp_3d, hw))

    cyl_origin = _add(entry_3d, _scale(up_3d, sign_angle * R))
    cyl_ref = _normalize(_scale(up_3d, -sign_angle))
    axis_sign = -sign_angle if entered_from_back else sign_angle
    cyl_axis = _normalize(_scale(fold_axis_3d, axis_sign))

    # Apply theta reversal for back entry AFTER axis setup (same as
    # step_export.py lines 569-574).  The axis_sign negation already
    # reverses the sweep direction; the theta reversal maps the perp
    # fractions onto the back-entry cylinder parametrisation.
    if entered_from_back:
        theta_min = abs(fold_def.angle) - frac_max * abs(fold_def.angle)
        theta_max = abs(fold_def.angle) - frac_min * abs(fold_def.angle)
    else:
        theta_min = frac_min * abs(fold_def.angle)
        theta_max = frac_max * abs(fold_def.angle)

    sweep = theta_max - theta_min
    if sweep < 1e-9:
        return None

    if sign_angle >= 0:
        inner_r, outer_r = R, R + thickness
    else:
        inner_r, outer_r = R - thickness, R

    if axis_sign >= 0:
        al_min, al_max = along_min, along_max
    else:
        al_min, al_max = -along_max, -along_min

    # --- build profile at theta_min ------------------------------------
    tangent = _normalize(_cross(cyl_axis, cyl_ref))
    cos_t = math.cos(theta_min)
    sin_t = math.sin(theta_min)
    radial = _add(_scale(cyl_ref, cos_t), _scale(tangent, sin_t))

    def _prof_pt(along, r):
        return _add(_add(cyl_origin, _scale(cyl_axis, along)),
                    _scale(radial, r))

    # Try to include arcs in the along-boundary profile edges.
    # If construction fails, fall back to rectangular profile.
    profile_edges = _profile_with_arcs(
        region, fold_def, original_segments, recipe_defs,
        cyl_origin, cyl_axis, radial, inner_r, outer_r, al_min, al_max,
    )

    if profile_edges is None:
        # Simple rectangular profile
        p1 = _prof_pt(al_min, inner_r)
        p2 = _prof_pt(al_max, inner_r)
        p3 = _prof_pt(al_max, outer_r)
        p4 = _prof_pt(al_min, outer_r)
        profile_edges = [
            Edge.make_line(_vec(p1), _vec(p2)),   # inner (along axis)
            Edge.make_line(_vec(p2), _vec(p3)),   # end cap
            Edge.make_line(_vec(p3), _vec(p4)),   # outer (along axis)
            Edge.make_line(_vec(p4), _vec(p1)),   # start cap
        ]

    try:
        profile_wire = _make_wire(profile_edges)
        profile_face = _make_face(profile_wire)
        if profile_face is None:
            raise ValueError("profile face failed")
        return _revolve_face(profile_face, cyl_origin, cyl_axis, sweep)
    except Exception:
        # Fall back to rectangular profile if arc profile fails
        p1 = _prof_pt(al_min, inner_r)
        p2 = _prof_pt(al_max, inner_r)
        p3 = _prof_pt(al_max, outer_r)
        p4 = _prof_pt(al_min, outer_r)
        rect_edges = [
            Edge.make_line(_vec(p1), _vec(p2)),
            Edge.make_line(_vec(p2), _vec(p3)),
            Edge.make_line(_vec(p3), _vec(p4)),
            Edge.make_line(_vec(p4), _vec(p1)),
        ]
        rw = _make_wire(rect_edges)
        rf = _make_face(rw)
        return _revolve_face(rf, cyl_origin, cyl_axis, sweep)


def _profile_with_arcs(region, fold_def, original_segments, recipe_defs,
                       cyl_origin, cyl_axis, radial,
                       inner_r, outer_r, al_min, al_max):
    """
    Build profile edges that include exact arcs where the board outline
    has fillets intersecting the bend zone.

    Returns a list of Edge, or None to fall back to a rectangle.
    """
    if not original_segments:
        return None

    tagged = _recover_arcs(region.outline, original_segments)
    has_arcs = any(e.type == "arc" for e in tagged)
    if not has_arcs:
        return None

    # Project each outline vertex into (along, perp) fold-local coords
    fold_c = fold_def.center
    verts_ap = []
    for p in region.outline:
        dx = p[0] - fold_c[0]
        dy = p[1] - fold_c[1]
        al = dx * fold_def.axis[0] + dy * fold_def.axis[1]
        pe = dx * fold_def.perp[0] + dy * fold_def.perp[1]
        verts_ap.append((al, pe))


    # Classify outline edges as "along inner", "along outer", or "perp boundary"
    # Inner boundary: edges near perp_min; Outer boundary: edges near perp_max
    # Perp boundaries: edges near along_min or along_max
    perp_vals = [v[1] for v in verts_ap]
    pmin, pmax = min(perp_vals), max(perp_vals)
    tol = fold_def.zone_width * 0.1

    # Collect the "inner" edges (near pmin) and "outer" edges (near pmax)
    inner_edges: list = []  # profile inner boundary (along axis, at inner_r)
    outer_edges: list = []  # profile outer boundary (along axis, at outer_r)

    for i, te in enumerate(tagged):
        ap1 = verts_ap[i]
        ap2 = verts_ap[(i + 1) % len(verts_ap)]
        avg_perp = (ap1[1] + ap2[1]) / 2

        if abs(avg_perp - pmin) < tol:
            inner_edges.append((te, ap1, ap2))
        elif abs(avg_perp - pmax) < tol:
            outer_edges.append((te, ap1, ap2))

    if not inner_edges and not outer_edges:
        return None

    # Helper to make a profile edge from a tagged edge
    def _make_profile_edge(te, r):
        # Map the 2D edge to the profile plane (along, radial)
        al_s = (te.start[0] - fold_c[0]) * fold_def.axis[0] + \
               (te.start[1] - fold_c[1]) * fold_def.axis[1]
        al_e = (te.end[0] - fold_c[0]) * fold_def.axis[0] + \
               (te.end[1] - fold_c[1]) * fold_def.axis[1]

        start_3d = _add(_add(cyl_origin, _scale(cyl_axis, al_s)),
                        _scale(radial, r))
        end_3d = _add(_add(cyl_origin, _scale(cyl_axis, al_e)),
                      _scale(radial, r))

        if te.type == "arc" and te.center is not None:
            al_m_2d = _arc_midpoint_2d(
                te.start, te.end, te.center, te.radius, te.ccw)
            al_m = (al_m_2d[0] - fold_c[0]) * fold_def.axis[0] + \
                   (al_m_2d[1] - fold_c[1]) * fold_def.axis[1]
            mid_3d = _add(_add(cyl_origin, _scale(cyl_axis, al_m)),
                          _scale(radial, r))
            try:
                return Edge.make_three_point_arc(
                    _vec(start_3d), _vec(mid_3d), _vec(end_3d))
            except Exception:
                pass
        return Edge.make_line(_vec(start_3d), _vec(end_3d))

    # Build profile: inner edges → end cap → outer edges (reversed) → start cap
    try:
        edges: list = []

        # Sort inner edges by along coordinate
        inner_sorted = sorted(inner_edges, key=lambda x: x[1][0])
        for te, _, _ in inner_sorted:
            edges.append(_make_profile_edge(te, inner_r))

        # End cap at along_max
        last_inner = _add(_add(cyl_origin, _scale(cyl_axis, al_max)),
                          _scale(radial, inner_r))
        first_outer = _add(_add(cyl_origin, _scale(cyl_axis, al_max)),
                           _scale(radial, outer_r))
        edges.append(Edge.make_line(_vec(last_inner), _vec(first_outer)))

        # Outer edges (reversed direction: along_max → along_min)
        outer_sorted = sorted(outer_edges, key=lambda x: x[1][0], reverse=True)
        for te, _, _ in outer_sorted:
            # Reverse the edge direction
            rev_te = TaggedEdge(
                type=te.type, start=te.end, end=te.start,
                center=te.center, radius=te.radius,
                ccw=not te.ccw if te.type == "arc" else te.ccw,
            )
            edges.append(_make_profile_edge(rev_te, outer_r))

        # Start cap at along_min
        last_outer = _add(_add(cyl_origin, _scale(cyl_axis, al_min)),
                          _scale(radial, outer_r))
        first_inner = _add(_add(cyl_origin, _scale(cyl_axis, al_min)),
                           _scale(radial, inner_r))
        edges.append(Edge.make_line(_vec(last_outer), _vec(first_inner)))

        return edges
    except Exception:
        return None


# =====================================================================
# Stiffener solid
# =====================================================================

def _stiffener_segments_to_outline_segments(seg_dicts):
    """Convert stiffener segment dicts to OutlineSegment objects.

    This allows reusing ``_recover_arcs`` (same arc matching as the PCB
    outline) instead of heuristic arc detection.
    """
    try:
        from .geometry import OutlineSegment
    except ImportError:
        from geometry import OutlineSegment

    result = []
    for s in seg_dicts:
        if s['type'] == 'arc' and s.get('center'):
            result.append(OutlineSegment(
                type='arc',
                start=s['start'],
                end=s['end'],
                center=s['center'],
                radius=s['radius'],
                mid=s.get('mid'),
            ))
        else:
            result.append(OutlineSegment(
                type='line',
                start=s['start'],
                end=s['end'],
            ))
    return result


def _build_stiffener_ocp(stiff, regions, pcb_thickness):
    """Build a flat extruded solid for a stiffener.

    When the stiffener has arc/line segment metadata from KiCad
    (``stiff.segments``), uses ``_recover_arcs`` for exact arc edges
    (same approach as the PCB outline).  Otherwise falls back to
    straight-line polygon or heuristic arc detection.
    """
    containing = find_containing_region(stiff.centroid, regions)
    if containing is None:
        return None

    recipe_defs = _recipe_with_fold_defs(containing.fold_recipe)
    normal = _compute_region_normal(containing, recipe_defs)
    n = _normalize(normal)

    if stiff.side == "bottom":
        offset = _scale(n, -(pcb_thickness + stiff.thickness))
    else:
        offset = (0, 0, 0)
    extr_dir = _scale(n, stiff.thickness)

    # Helper: transform + offset a 2D point
    def _xform(p2d):
        p3 = transform_point(p2d, recipe_defs)
        return _add(p3, offset) if stiff.side == "bottom" else p3

    outline = stiff.outline
    if not isinstance(outline, (list, tuple)) or len(outline) < 3:
        return None

    # Convert segment metadata to OutlineSegment objects if available
    stiff_segs = None
    if stiff.segments:
        stiff_segs = _stiffener_segments_to_outline_segments(stiff.segments)

    # Build outer wire — use _recover_arcs if we have segment metadata
    outer_wire = None
    if stiff_segs:
        tagged = _recover_arcs(outline, stiff_segs)
        # Build wire using same path as PCB outline: transform + arc edges
        # We need a custom recipe that includes the offset for bottom stiffeners
        outer_wire = _make_3d_wire_xform(tagged, _xform, n)

    if outer_wire is None:
        outer_wire = _make_polygon_wire(_xform, outline, n)
    if outer_wire is None:
        return None

    # Build cutout hole wires (reversed winding for CW)
    hole_wires: list = []
    for ci, cutout in enumerate(stiff.cutouts):
        cut_verts = cutout if isinstance(cutout, (list, tuple)) else list(cutout)
        if len(cut_verts) < 3:
            continue

        hw = None

        # Try arc recovery from cutout segment metadata
        cut_seg_dicts = None
        if (stiff.cutout_segments and ci < len(stiff.cutout_segments)
                and stiff.cutout_segments[ci]):
            cut_seg_dicts = stiff.cutout_segments[ci]

        if cut_seg_dicts:
            cut_segs = _stiffener_segments_to_outline_segments(cut_seg_dicts)
            # Cutout vertices are already CW (ensured by stiffener extraction)
            # — use them as-is, no reversal needed for OCP hole wires
            tagged = _recover_arcs(cut_verts, cut_segs)
            hw = _make_3d_wire_xform(tagged, _xform, n)

        # Fallback: check if it's a circle
        if hw is None:
            nc = len(cut_verts)
            cx = sum(p[0] for p in cut_verts) / nc
            cy = sum(p[1] for p in cut_verts) / nc
            dists = [math.sqrt((p[0] - cx) ** 2 + (p[1] - cy) ** 2)
                     for p in cut_verts]
            avg_r = sum(dists) / len(dists)
            max_dev = max(abs(d - avg_r) for d in dists)

            if nc >= 6 and max_dev < avg_r * 0.08:
                pe = _xform((cx + avg_r, cy))
                pw = _xform((cx - avg_r, cy))
                pn = _xform((cx, cy + avg_r))
                ps = _xform((cx, cy - avg_r))
                pts = _snap_to_plane([pe, pn, pw, ps], n)
                try:
                    a1 = Edge.make_three_point_arc(
                        _vec(pts[0]), _vec(pts[1]), _vec(pts[2]))
                    a2 = Edge.make_three_point_arc(
                        _vec(pts[2]), _vec(pts[3]), _vec(pts[0]))
                    hw = _make_wire([a1, a2])
                except Exception:
                    pass

        # Final fallback: polygon (already CW, no reversal)
        if hw is None:
            hw = _make_polygon_wire(_xform, cut_verts, n)

        if hw is not None:
            hole_wires.append(hw)

    face = _make_face(outer_wire, hole_wires if hole_wires else None)
    if face is None:
        return None
    return _extrude_face(face, extr_dir)


def _make_3d_wire_xform(tagged_edges, transform_fn, normal):
    """Build a 3D wire from tagged edges using a custom transform function.

    Like ``_make_3d_wire`` but uses ``transform_fn(p2d) -> p3d`` instead
    of ``transform_point(p2d, recipe)``.
    """
    n = _normalize(normal)
    edges: list = []

    prev_end_3d = None
    for te in tagged_edges:
        if te.type == "arc" and te.center is not None:
            s2d, mid_2d, e2d = _arc_snapped_2d(te)
            start_3d = transform_fn(s2d)
            mid_3d = transform_fn(mid_2d)
            end_3d = transform_fn(e2d)

            d = _sub(end_3d, start_3d)
            if math.sqrt(_dot(d, d)) < 1e-9:
                continue

            if prev_end_3d is not None:
                gap = _sub(start_3d, prev_end_3d)
                if math.sqrt(_dot(gap, gap)) > 1e-6:
                    edges.append(Edge.make_line(
                        _vec(prev_end_3d), _vec(start_3d)))

            pts = _snap_to_plane([start_3d, mid_3d, end_3d], n)
            try:
                edges.append(Edge.make_three_point_arc(
                    _vec(pts[0]), _vec(pts[1]), _vec(pts[2])))
                prev_end_3d = pts[2]
                continue
            except Exception:
                pass
            edges.append(Edge.make_line(_vec(start_3d), _vec(end_3d)))
            prev_end_3d = end_3d
        else:
            start_3d = prev_end_3d if prev_end_3d else transform_fn(te.start)
            end_3d = transform_fn(te.end)
            d = _sub(end_3d, start_3d)
            if math.sqrt(_dot(d, d)) < 1e-9:
                prev_end_3d = end_3d
                continue
            edges.append(Edge.make_line(_vec(start_3d), _vec(end_3d)))
            prev_end_3d = end_3d

    if not edges:
        return None
    return _make_wire(edges)


def _make_polygon_wire(transform_fn, verts_2d, normal):
    """Build a 3D polygon wire from 2D vertices — straight edges only."""
    pts_3d = [transform_fn(v) for v in verts_2d]
    nv = len(pts_3d)
    if nv < 3:
        return None
    edges: list = []
    for i in range(nv):
        p1 = pts_3d[i]
        p2 = pts_3d[(i + 1) % nv]
        d = _sub(p2, p1)
        if math.sqrt(_dot(d, d)) < 1e-9:
            continue
        edges.append(Edge.make_line(_vec(p1), _vec(p2)))
    if not edges:
        return None
    return _make_wire(edges)
