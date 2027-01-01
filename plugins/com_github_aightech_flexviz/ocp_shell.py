"""Builds the folded board as one closed OpenCASCADE shell. Needs build123d."""

import math

from build123d import Edge, Wire, Face, Solid, Compound

try:
    from .ocp_compat import (
        as_shell, as_wire, BRep_Tool, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing, BRepGProp, BRepOffsetAPI_ThruSections,
        BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol, GeomAbs_C2, GeomAPI_PointsToBSpline,
        GeomAPI_PointsToBSplineSurface, gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec, GProp_GProps,
        PointArray1, PointArray2, ShapeFix_Solid, TopAbs_FACE, TopAbs_SHELL, TopExp_Explorer,
        TopLoc_Location,
    )
except ImportError:
    from ocp_compat import (
        as_shell, as_wire, BRep_Tool, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing, BRepGProp, BRepOffsetAPI_ThruSections,
        BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol, GeomAbs_C2, GeomAPI_PointsToBSpline,
        GeomAPI_PointsToBSplineSurface, gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec, GProp_GProps,
        PointArray1, PointArray2, ShapeFix_Solid, TopAbs_FACE, TopAbs_SHELL, TopExp_Explorer,
        TopLoc_Location,
    )

try:
    from .bend_transform import (
        transform_point, compute_normal, _rotation_matrix_around_axis, _apply_rotation,
        _multiply_matrices,
    )
    from .outline_arcs import _recover_arcs, _point_on_arc, TaggedEdge
    from .step_regions import _compute_region_normal, _is_bend_region, _recipe_with_fold_defs
    from .polygon_ops import signed_area
    from .vectors import _normalize, _cross, _sub, _add, _scale, _dot
except ImportError:
    from bend_transform import (
        transform_point, compute_normal, _rotation_matrix_around_axis, _apply_rotation,
        _multiply_matrices,
    )
    from outline_arcs import _recover_arcs, _point_on_arc, TaggedEdge
    from step_regions import _compute_region_normal, _is_bend_region, _recipe_with_fold_defs
    from polygon_ops import signed_area
    from vectors import _normalize, _cross, _sub, _add, _scale, _dot


try:
    from .ocp_shapes import (
        _vec, _make_wire, _make_face, _snap_pt_to_arc_2d, _arc_edge_3d, _make_3d_wire,
        _make_polygon_wire_3d, _match_circle_hole, _make_circle_wire_3d, _build_flat_solid_ocp,
        _build_bend_solid_ocp,
    )
except ImportError:
    from ocp_shapes import (
        _vec, _make_wire, _make_face, _snap_pt_to_arc_2d, _arc_edge_3d, _make_3d_wire,
        _make_polygon_wire_3d, _match_circle_hole, _make_circle_wire_3d, _build_flat_solid_ocp,
        _build_bend_solid_ocp,
    )


# =====================================================================
# Unified PCB solid construction (shell sewing — no boolean fuse)
# =====================================================================

def _edge_key_2d(p1, p2, decimals=5):
    """Canonical key for a 2D edge, order-independent."""
    a = (round(p1[0], decimals), round(p1[1], decimals))
    b = (round(p2[0], decimals), round(p2[1], decimals))
    return (a, b) if a <= b else (b, a)


def _build_edge_frequency(regions):
    """Count how many regions each outline edge appears in.

    Perimeter edges (board outline, cutout walls) appear once.
    Internal edges (fold zone boundaries) appear twice.
    """
    freq: dict = {}
    for region in regions:
        nv = len(region.outline)
        for i in range(nv):
            key = _edge_key_2d(region.outline[i], region.outline[(i + 1) % nv])
            freq[key] = freq.get(key, 0) + 1
    return freq


def _translation_trsf(vec):
    """Create a gp_Trsf for translation by a 3D vector tuple."""
    trsf = gp_Trsf()
    trsf.SetTranslation(gp_Vec(vec[0], vec[1], vec[2]))
    return trsf


def _build_flat_skin_faces(region, recipe_defs, thickness,
                           outline_segments, cutout_segments, circle_holes):
    """Build top face, bottom face, and cutout wall faces for a flat region.

    ``outline_segments`` is used for outer boundary arc recovery.
    ``cutout_segments`` is used for hole arc recovery (kept separate to
    prevent cross-contamination that causes wild arc faces).

    No side faces are created here — those are handled by
    ``_build_perimeter_side_faces`` for outline edges that lie on
    the board perimeter.
    """
    normal = _compute_region_normal(region, recipe_defs)
    n = _normalize(normal)

    # --- Outer wire (top) with arc recovery (outline segments only) ---
    if outline_segments:
        tagged_edges = _recover_arcs(region.outline, outline_segments)
    else:
        nv = len(region.outline)
        tagged_edges = [
            TaggedEdge(type="line",
                       start=region.outline[i],
                       end=region.outline[(i + 1) % nv])
            for i in range(nv)
        ]

    outer_wire_top = _make_3d_wire(tagged_edges, recipe_defs, normal)
    if outer_wire_top is None:
        return []

    # --- Hole wires (top) — circles, arc-recovered, or polygon fallback ---
    hole_wires_top: list = []
    for hole in region.holes:
        hw = None

        # 1) Try exact circle match
        if circle_holes:
            match = _match_circle_hole(hole, circle_holes)
            if match:
                cx, cy, r = match
                hw = _make_circle_wire_3d((cx, cy), r, recipe_defs, normal)

        # 2) Try arc recovery from cutout segments only
        if hw is None and cutout_segments:
            hole_tagged = _recover_arcs(hole, cutout_segments)
            if any(e.type == "arc" for e in hole_tagged):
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
            hole_wires_top.append(hw)

    # --- Top face ---
    top_face = _make_face(outer_wire_top,
                          hole_wires_top if hole_wires_top else None)
    if top_face is None:
        return []

    # --- Bottom face (per-vertex normal offset, reversed winding) ---
    # Use compute_normal at each vertex for the offset direction.
    # This matches how the bend zone computes its bottom surface,
    # ensuring no gap at the flat-bend boundary.
    nv = len(region.outline)
    bot_tagged = list(reversed(tagged_edges))
    bot_tagged = [
        TaggedEdge(type=e.type, start=e.end, end=e.start,
                   center=e.center, radius=e.radius,
                   ccw=(not e.ccw) if e.type == "arc" else e.ccw)
        for e in bot_tagged
    ]

    # Build a recipe that applies per-point normal offset for bottom
    def _bot_transform(p2d):
        pt = transform_point(p2d, recipe_defs)
        nrm = compute_normal(p2d, recipe_defs)
        return _add(pt, _scale(nrm, -thickness))

    bot_edges = []
    for te in bot_tagged:
        s3 = _bot_transform(te.start)
        e3 = _bot_transform(te.end)
        d = _sub(e3, s3)
        if math.sqrt(_dot(d, d)) < 1e-9:
            continue
        if te.type == "arc" and te.center is not None:
            arc_edge = _arc_edge_3d(te, _bot_transform, n,
                                    start_3d=s3, end_3d=e3)
            if arc_edge is not None:
                bot_edges.append(arc_edge)
                continue
        bot_edges.append(Edge.make_line(_vec(s3), _vec(e3)))

    if not bot_edges:
        return []
    outer_wire_bot = _make_wire(bot_edges)

    # Hole wires for bottom — simple translation is fine (holes are
    # small and far from fold boundaries)
    offset_vec = (-n[0] * thickness, -n[1] * thickness, -n[2] * thickness)
    loc = TopLoc_Location(_translation_trsf(offset_vec))
    hole_wires_bot: list = []
    for hw in hole_wires_top:
        hole_wires_bot.append(Wire(as_wire(
            hw.wrapped.Moved(loc).Reversed())))

    bottom_face = _make_face(outer_wire_bot,
                             hole_wires_bot if hole_wires_bot else None)
    if bottom_face is None:
        return []

    faces = [top_face, bottom_face]

    # --- Cutout wall faces (extrude each hole wire in -normal direction) ---
    extrude_vec = gp_Vec(offset_vec[0], offset_vec[1], offset_vec[2])
    for hw in hole_wires_top:
        try:
            prism = BRepPrimAPI_MakePrism(hw.wrapped, extrude_vec)
            prism.Build()
            if prism.IsDone():
                exp = TopExp_Explorer(prism.Shape(), TopAbs_FACE)
                while exp.More():
                    faces.append(Face(exp.Current()))
                    exp.Next()
        except Exception:
            pass

    return faces


def _build_bend_skin_faces(region, recipe_defs, thickness, original_segments,
                           edge_freq=None):
    """Build skin faces for a bend region.

    Straight-sided rectangular regions are revolved, which gives exact
    cylinders. Any other region (arcs, slanted edges, notches) follows its
    outline with a B-spline surface, because a revolved profile would fill
    the region's whole bounding rectangle.
    """
    if _is_fold_aligned_rectangle(region, recipe_defs):
        return _build_bend_skin_faces_revolve(
            region, recipe_defs, thickness, original_segments)
    return _build_bend_skin_faces_bspline(
        region, recipe_defs, thickness, original_segments, edge_freq)


def _is_fold_aligned_rectangle(region, recipe_defs, tolerance=1e-4):
    """True when the region is a rectangle with sides along and across its fold."""
    fold = next((entry[0] for entry in reversed(recipe_defs)
                 if entry[1] == "IN_ZONE"), None)
    if fold is None:
        return False
    local = [((x - fold.center[0]) * fold.axis[0] + (y - fold.center[1]) * fold.axis[1],
              (x - fold.center[0]) * fold.perp[0] + (y - fold.center[1]) * fold.perp[1])
             for x, y in region.outline]
    along, across = [p[0] for p in local], [p[1] for p in local]
    box_area = (max(along) - min(along)) * (max(across) - min(across))
    return abs(abs(signed_area(local)) - box_area) <= tolerance * max(box_area, tolerance)


def _build_bend_skin_faces_revolve(region, recipe_defs, thickness,
                                   original_segments):
    """Build bend skin faces using exact profile-revolve (no arcs)."""
    fold_def = None
    entered_from_back = False
    for entry in reversed(recipe_defs):
        if entry[1] == "IN_ZONE":
            fold_def = entry[0]
            entered_from_back = entry[2] if len(entry) > 2 else False
            break
    if fold_def is None:
        return _build_flat_skin_faces(region, recipe_defs, thickness,
                                      original_segments, [], None)

    prior_recipe = recipe_defs[:-1]
    hw = fold_def.zone_width / 2
    R = fold_def.radius

    perp_dists = []
    along_dists = []
    for p in region.outline:
        dx = p[0] - fold_def.center[0]
        dy = p[1] - fold_def.center[1]
        perp_dists.append(dx * fold_def.perp[0] + dy * fold_def.perp[1])
        along_dists.append(dx * fold_def.axis[0] + dy * fold_def.axis[1])

    perp_min, perp_max = min(perp_dists), max(perp_dists)
    along_min, along_max = min(along_dists), max(along_dists)

    zw = fold_def.zone_width
    frac_min = max(0, perp_min + hw) / zw if zw > 0 else 0
    frac_max = min(zw, perp_max + hw) / zw if zw > 0 else 0
    sign_angle = 1.0 if fold_def.angle >= 0 else -1.0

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

    if entered_from_back:
        theta_min = abs(fold_def.angle) - frac_max * abs(fold_def.angle)
        theta_max = abs(fold_def.angle) - frac_min * abs(fold_def.angle)
    else:
        theta_min = frac_min * abs(fold_def.angle)
        theta_max = frac_max * abs(fold_def.angle)

    sweep = theta_max - theta_min
    if sweep < 1e-9:
        return []

    if sign_angle >= 0:
        inner_r, outer_r = R, R + thickness
    else:
        inner_r, outer_r = R - thickness, R

    if axis_sign >= 0:
        al_min, al_max = along_min, along_max
    else:
        al_min, al_max = -along_max, -along_min

    tangent = _normalize(_cross(cyl_axis, cyl_ref))
    cos_t = math.cos(theta_min)
    sin_t = math.sin(theta_min)
    radial = _add(_scale(cyl_ref, cos_t), _scale(tangent, sin_t))

    def _prof_pt(along, r):
        return _add(_add(cyl_origin, _scale(cyl_axis, along)),
                    _scale(radial, r))

    p1 = _prof_pt(al_min, inner_r)
    p2 = _prof_pt(al_max, inner_r)
    p3 = _prof_pt(al_max, outer_r)
    p4 = _prof_pt(al_min, outer_r)
    profile_edges = [
        Edge.make_line(_vec(p1), _vec(p2)),
        Edge.make_line(_vec(p2), _vec(p3)),
        Edge.make_line(_vec(p3), _vec(p4)),
        Edge.make_line(_vec(p4), _vec(p1)),
    ]

    ax = gp_Ax1(
        gp_Pnt(cyl_origin[0], cyl_origin[1], cyl_origin[2]),
        gp_Dir(cyl_axis[0], cyl_axis[1], cyl_axis[2]),
    )

    faces: list = []
    for edge in profile_edges:
        try:
            revol = BRepPrimAPI_MakeRevol(edge.wrapped, ax, sweep)
            revol.Build()
            if revol.IsDone():
                faces.append(Face(revol.Shape()))
        except Exception:
            pass
    return faces


def _build_bend_skin_faces_bspline(region, recipe_defs, thickness,
                                    original_segments, edge_freq=None):
    """Build bend skin faces using B-spline surfaces (for arcs).

    Builds top and bottom B-spline surfaces independently, then
    constructs side faces by lofting between **shared** B-spline edge
    objects.  All three face types (top, bottom, side) reference the
    same OCP Edge objects at their boundaries — zero mismatch.
    """

    fold_def = None
    for entry in reversed(recipe_defs):
        if entry[1] == "IN_ZONE":
            fold_def = entry[0]
            break
    if fold_def is None:
        return _build_flat_skin_faces(region, recipe_defs, thickness,
                                      original_segments, [], None)

    cx, cy = fold_def.center
    ax_d, ay_d = fold_def.axis
    px_d, py_d = fold_def.perp

    along_vals = []
    perp_vals = []
    for p in region.outline:
        dx, dy = p[0] - cx, p[1] - cy
        along_vals.append(dx * ax_d + dy * ay_d)
        perp_vals.append(dx * px_d + dy * py_d)
    al_min, al_max = min(along_vals), max(along_vals)
    pe_min, pe_max = min(perp_vals), max(perp_vals)

    # Build grid values: regular spacing PLUS exact outline vertex
    # positions.  This ensures the B-spline surface passes through the
    # exact boundary vertices, eliminating gaps with adjacent faces.
    def _grid_values(vmin, vmax, step, exact_vals):
        """Sorted unique values: regular spacing merged with exact points."""
        vals = set()
        n = max(2, int((vmax - vmin) / step) + 1)
        for i in range(n):
            vals.add(round(vmin + (vmax - vmin) * i / (n - 1), 8))
        for v in exact_vals:
            if vmin - 1e-6 <= v <= vmax + 1e-6:
                vals.add(round(v, 8))
        return sorted(vals)

    al_grid = _grid_values(al_min, al_max, 0.5, along_vals)
    pe_grid = _grid_values(pe_min, pe_max, 0.3, perp_vals)
    n_along = len(al_grid)
    n_perp = len(pe_grid)
    nv = len(region.outline)

    # --- Helper: 3D point on top or bottom surface ---
    def _pt3d(idx, bottom=False):
        p2d = region.outline[idx % nv]
        pt = transform_point(p2d, recipe_defs)
        if bottom:
            nrm = compute_normal(p2d, recipe_defs)
            pt = _add(pt, _scale(nrm, -thickness))
        return pt

    def _is_edge_perim(ei):
        k = _edge_key_2d(region.outline[ei],
                         region.outline[(ei + 1) % nv])
        return (edge_freq.get(k, 1) < 2) if edge_freq else True

    # --- Build perimeter chains (shared between top, bottom, side) ---
    start = 0
    for s in range(nv):
        if not _is_edge_perim(s):
            start = s
            break

    # Walk outline from an internal edge, collecting chains
    chains = []  # list of vertex-index lists
    i = 0
    while i < nv:
        ei = (start + i) % nv
        if _is_edge_perim(ei):
            chain = [ei]
            while i < nv:
                ej = (start + i) % nv
                if not _is_edge_perim(ej):
                    break
                chain.append((ej + 1) % nv)
                i += 1
            chains.append(chain)
        else:
            i += 1

    # --- Build B-spline edges for each chain (top and bottom) ---
    def _make_bspline_edge(pts_3d):
        """Fit B-spline through 3D points."""
        if len(pts_3d) < 2:
            return None
        if len(pts_3d) == 2:
            d = _sub(pts_3d[1], pts_3d[0])
            if math.sqrt(_dot(d, d)) < 1e-9:
                return None
            return Edge.make_line(_vec(pts_3d[0]), _vec(pts_3d[1]))
        arr = PointArray1(1, len(pts_3d))
        for k, pt in enumerate(pts_3d):
            arr.SetValue(k + 1, gp_Pnt(pt[0], pt[1], pt[2]))
        bsp = GeomAPI_PointsToBSpline(arr, 3, 8)
        if not bsp.IsDone():
            return None
        emk = BRepBuilderAPI_MakeEdge(bsp.Curve())
        emk.Build()
        return Edge(emk.Shape()) if emk.IsDone() else None

    # Pre-compute shared B-spline edges.
    # For edges on arcs, intermediate points are sampled along the arc
    # circle (not the chord) so the 3D curve follows the true folded path.
    arc_segs = [s for s in original_segments
                if s.type == "arc" and s.center is not None
                ] if original_segments else []

    top_chain_edges = []
    bot_chain_edges = []
    for chain in chains:
        top_pts = []
        bot_pts = []
        for ci in range(len(chain)):
            top_pts.append(_pt3d(chain[ci], False))
            bot_pts.append(_pt3d(chain[ci], True))
            if ci < len(chain) - 1:
                p1_raw = region.outline[chain[ci] % nv]
                p2_raw = region.outline[chain[ci + 1] % nv]

                # Check if this edge is on an arc and snap endpoints
                matched_arc = None
                for arc in arc_segs:
                    if (_point_on_arc(p1_raw, arc) and
                            _point_on_arc(p2_raw, arc)):
                        matched_arc = arc
                        break

                if matched_arc:
                    p1 = _snap_pt_to_arc_2d(p1_raw, matched_arc.center,
                                            matched_arc.radius)
                    p2 = _snap_pt_to_arc_2d(p2_raw, matched_arc.center,
                                            matched_arc.radius)
                else:
                    p1, p2 = p1_raw, p2_raw

                dist = math.sqrt((p2[0]-p1[0])**2 + (p2[1]-p1[1])**2)
                n_sub = max(0, int(dist / 0.3) - 1)

                for si in range(1, n_sub + 1):
                    frac = si / (n_sub + 1)
                    if matched_arc is not None:
                        # Interpolate along the arc circle
                        acx, acy = matched_arc.center
                        a1 = math.atan2(p1[1]-acy, p1[0]-acx)
                        a2 = math.atan2(p2[1]-acy, p2[0]-acx)
                        sx, sy = p1[0]-acx, p1[1]-acy
                        ex, ey = p2[0]-acx, p2[1]-acy
                        ccw = (sx*ey - sy*ex) > 0
                        if ccw:
                            sweep = a2 - a1
                            if sweep <= 0:
                                sweep += 2*math.pi
                        else:
                            sweep = a2 - a1
                            if sweep >= 0:
                                sweep -= 2*math.pi
                        angle = a1 + sweep * frac
                        pm = (acx + matched_arc.radius * math.cos(angle),
                              acy + matched_arc.radius * math.sin(angle))
                    else:
                        # Linear interpolation (chord)
                        pm = (p1[0]+frac*(p2[0]-p1[0]),
                              p1[1]+frac*(p2[1]-p1[1]))

                    top_pts.append(transform_point(pm, recipe_defs))
                    nrm = compute_normal(pm, recipe_defs)
                    bot_pts.append(_add(
                        transform_point(pm, recipe_defs),
                        _scale(nrm, -thickness)))

        top_chain_edges.append(_make_bspline_edge(top_pts))
        bot_chain_edges.append(_make_bspline_edge(bot_pts))

    # --- Assemble trimming wires using shared edges ---
    def _build_wire(chain_edges, bottom=False):
        """Build a closed wire from chain edges + fold-boundary lines."""
        edges = []
        ci = 0
        i = 0
        while i < nv:
            ei = (start + i) % nv
            if _is_edge_perim(ei):
                # Insert the pre-computed chain edge
                if ci < len(chain_edges) and chain_edges[ci] is not None:
                    edges.append(chain_edges[ci])
                # Skip to end of chain
                while i < nv:
                    ej = (start + i) % nv
                    if not _is_edge_perim(ej):
                        break
                    i += 1
                ci += 1
            else:
                p1 = _pt3d(ei, bottom)
                p2 = _pt3d((ei + 1) % nv, bottom)
                d = _sub(p2, p1)
                if math.sqrt(_dot(d, d)) > 1e-9:
                    edges.append(Edge.make_line(_vec(p1), _vec(p2)))
                i += 1
        return _make_wire(edges) if edges else None

    # --- Build B-spline surfaces ---
    def _build_surface(bottom=False):
        grid = PointArray2(1, n_along, 1, n_perp)
        for gi, al in enumerate(al_grid):
            for gj, pe in enumerate(pe_grid):
                x = cx + al * ax_d + pe * px_d
                y = cy + al * ay_d + pe * py_d
                pt = transform_point((x, y), recipe_defs)
                if bottom:
                    nrm = compute_normal((x, y), recipe_defs)
                    pt = _add(pt, _scale(nrm, -thickness))
                grid.SetValue(gi + 1, gj + 1,
                              gp_Pnt(pt[0], pt[1], pt[2]))
        maker = GeomAPI_PointsToBSplineSurface(grid, 3, 8, GeomAbs_C2, 0.001)
        return maker.Surface() if maker.IsDone() else None

    faces: list = []

    # Top face
    top_surface = _build_surface(False)
    top_wire = _build_wire(top_chain_edges, False)
    if top_surface and top_wire:
        try:
            fm = BRepBuilderAPI_MakeFace(top_surface, top_wire.wrapped, True)
            fm.Build()
            if fm.IsDone() and not fm.Face().IsNull():
                faces.append(Face(fm.Face()))
        except Exception:
            pass

    # Bottom face (reversed wire)
    bot_surface = _build_surface(True)
    bot_wire = _build_wire(bot_chain_edges, True)
    if bot_surface and bot_wire:
        try:
            rev_wire = Wire(as_wire(bot_wire.wrapped.Reversed()))
            fm = BRepBuilderAPI_MakeFace(bot_surface, rev_wire.wrapped, True)
            fm.Build()
            if fm.IsDone() and not fm.Face().IsNull():
                faces.append(Face(fm.Face()))
        except Exception:
            pass

    # Side faces: loft between SHARED top and bottom chain edges
    for top_e, bot_e in zip(top_chain_edges, bot_chain_edges):
        if top_e is None or bot_e is None:
            continue
        try:
            tw = _make_wire([top_e])
            bw = _make_wire([bot_e])
            loft = BRepOffsetAPI_ThruSections(False, False, 1e-6)
            loft.AddWire(tw.wrapped)
            loft.AddWire(bw.wrapped)
            loft.Build()
            if loft.IsDone():
                exp = TopExp_Explorer(loft.Shape(), TopAbs_FACE)
                while exp.More():
                    faces.append(Face(exp.Current()))
                    exp.Next()
        except Exception:
            pass

    return faces


def _build_perimeter_side_faces(regions, thickness, outline_segments, edge_freq):
    """Build side faces for perimeter outline edges of flat regions.

    Uses ``_recover_arcs`` (which merges consecutive sub-edges on the
    same arc circle) so that each original arc produces a single smooth
    cylindrical side face instead of many faceted strips.
    """
    faces: list = []

    for region in regions:
        recipe_defs = _recipe_with_fold_defs(region.fold_recipe)

        if _is_bend_region(region.fold_recipe):
            continue

        normal = _compute_region_normal(region, recipe_defs)
        n = _normalize(normal)
        offset_vec = gp_Vec(-n[0] * thickness, -n[1] * thickness,
                            -n[2] * thickness)

        # Recover arcs with merge — gives one edge per original arc
        tagged = (_recover_arcs(region.outline, outline_segments)
                  if outline_segments else None)

        if tagged is None:
            nv = len(region.outline)
            tagged = [TaggedEdge(type="line",
                                 start=region.outline[i],
                                 end=region.outline[(i + 1) % nv])
                      for i in range(nv)]

        for te in tagged:
            # Check if this (merged) edge is a perimeter edge
            key = _edge_key_2d(te.start, te.end)
            if edge_freq.get(key, 0) >= 2:
                # Check with un-merged endpoints too (the merged edge
                # spans multiple original edges — check the first one)
                continue

            # Check perimeter by testing if start vertex is on any
            # internal edge
            is_internal = False
            nv = len(region.outline)
            for i in range(nv):
                if (abs(region.outline[i][0] - te.start[0]) < 1e-6 and
                        abs(region.outline[i][1] - te.start[1]) < 1e-6):
                    k = _edge_key_2d(region.outline[i],
                                     region.outline[(i + 1) % nv])
                    if edge_freq.get(k, 0) >= 2:
                        is_internal = True
                    break
            if is_internal:
                continue

            start_3d = transform_point(te.start, recipe_defs)
            end_3d = transform_point(te.end, recipe_defs)
            d = _sub(end_3d, start_3d)
            if math.sqrt(_dot(d, d)) < 1e-9:
                continue

            # Top edge — a true arc when the arc survived subdivision
            # intact, a B-spline when a fold boundary cut it.  Built with
            # the same helper and the same TaggedEdge as the flat top face
            # wire, so the two agree exactly and the shell sews closed.
            top_edge = None
            if te.type == "arc" and te.center is not None:
                top_edge = _arc_edge_3d(
                    te, lambda p: transform_point(p, recipe_defs), n,
                    start_3d=start_3d, end_3d=end_3d)


            if top_edge is None:
                top_edge = Edge.make_line(_vec(start_3d), _vec(end_3d))

            try:
                prism = BRepPrimAPI_MakePrism(top_edge.wrapped, offset_vec)
                prism.Build()
                if prism.IsDone():
                    faces.append(Face(prism.Shape()))
            except Exception:
                pass

    return faces


def _sew_to_solid(faces, tolerance=1e-4):
    """Sew faces into a closed shell and convert to a Solid.

    Returns a ``Solid`` on success, *None* on failure.
    """
    if not faces:
        return None

    sewer = BRepBuilderAPI_Sewing(tolerance)
    for f in faces:
        sewer.Add(f.wrapped)
    sewer.Perform()
    sewn = sewer.SewedShape()

    # Extract shells
    shells: list = []
    explorer = TopExp_Explorer(sewn, TopAbs_SHELL)
    while explorer.More():
        shells.append(as_shell(explorer.Current()))
        explorer.Next()

    # An open shell is not a solid, even though OCC will happily wrap it in one
    if not shells or not all(BRep_Tool.IsClosed_s(shell) for shell in shells):
        return None

    maker = BRepBuilderAPI_MakeSolid()
    for shell in shells:
        maker.Add(shell)

    if not maker.IsDone():
        return None

    raw_solid = maker.Solid()

    # Fix face orientations
    try:
        fixer = ShapeFix_Solid(raw_solid)
        fixer.Perform()
        raw_solid = fixer.Solid()
    except Exception:
        pass

    # Ensure positive volume (negative = inside-out normals)
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(raw_solid, props)
    if props.Mass() < 0:
        raw_solid.Reverse()

    return Solid(raw_solid)


def _build_unified_pcb_ocp(regions, thickness, original_segments,
                           circle_holes, cutout_segments):
    """Build the PCB as a single solid via face construction + sewing.

    Instead of building separate closed solids per region and fusing them
    (fragile when faces are coincident), this function constructs only the
    *exterior* skin faces and side walls, then sews them into one solid:

    * Flat regions → top + bottom planar faces, cutout wall faces.
    * Bend regions → inner/outer cylindrical faces + along-axis end caps
      (theta-boundary faces are discarded as they are internal).
    * Perimeter outline edges → side wall faces connecting top to bottom.

    ``original_segments`` is used for outline arc recovery (side faces,
    flat face outer boundaries).  ``cutout_segments`` is used only for
    hole arc recovery, keeping them separate to avoid cross-contamination.
    """
    # Flatten cutout segments for hole arc recovery (kept separate from outline)
    flat_cutout_segs: list = []
    if cutout_segments:
        for segs in cutout_segments:
            flat_cutout_segs.extend(segs)

    edge_freq = _build_edge_frequency(regions)

    all_faces: list = []
    for region in regions:
        recipe_defs = _recipe_with_fold_defs(region.fold_recipe)

        if _is_bend_region(region.fold_recipe):
            faces = _build_bend_skin_faces(
                region, recipe_defs, thickness, original_segments,
                edge_freq)
        else:
            faces = _build_flat_skin_faces(
                region, recipe_defs, thickness,
                original_segments, flat_cutout_segs, circle_holes)
        all_faces.extend(faces)

    # Side walls for perimeter outline edges — use outline segments ONLY
    side_faces = _build_perimeter_side_faces(
        regions, thickness, original_segments, edge_freq)
    all_faces.extend(side_faces)

    # Sew into a single solid
    solid = _sew_to_solid(all_faces)

    if solid is not None:
        return solid

    # Fallback: individual solids as a compound (no fuse)
    solids: list = []
    for region in regions:
        recipe_defs = _recipe_with_fold_defs(region.fold_recipe)
        if _is_bend_region(region.fold_recipe):
            s = _build_bend_solid_ocp(
                region, recipe_defs, thickness, original_segments)
        else:
            s = _build_flat_solid_ocp(
                region, recipe_defs, thickness, original_segments,
                circle_holes=circle_holes)
        if s is not None:
            solids.append(s)
    return Compound(solids) if solids else None
