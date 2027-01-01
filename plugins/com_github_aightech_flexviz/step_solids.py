"""Builds solids (flat regions, bends, triangle meshes) out of STEP entities."""

import math

try:
    from .vectors import _add, _cross, _dot, _normalize, _scale, _sub
except ImportError:
    from vectors import _add, _cross, _dot, _normalize, _scale, _sub


class SolidBuilder:
    """Solid-building part of StepWriter."""

    def build_flat_solid(self, outline_3d, holes_3d, normal, thickness):
        """
        Build a flat box-like solid from a polygon outline.

        Creates top face, bottom face (offset by -normal*thickness),
        and side faces connecting them.

        Args:
            outline_3d: list of (x,y,z) for the top face boundary
            holes_3d: list of hole polygons [[(x,y,z),...], ...] or None
            normal: outward surface normal of the top face
            thickness: extrusion distance along -normal

        Returns:
            MANIFOLD_SOLID_BREP entity ID
        """
        n = _normalize(normal)
        offset = _scale(n, -thickness)

        # Bottom face vertices (offset along -normal)
        bottom_outline = [_add(v, offset) for v in outline_3d]
        bottom_holes = None
        if holes_3d:
            bottom_holes = [[_add(v, offset) for v in hole] for hole in holes_3d]

        # Top face (normal pointing outward)
        top_face_id = self.add_planar_face(outline_3d, n, holes_3d)

        # Bottom face (normal pointing inward = -n, but reversed polygon)
        neg_n = _scale(n, -1.0)
        bottom_reversed = list(reversed(bottom_outline))
        bottom_holes_reversed = None
        if bottom_holes:
            bottom_holes_reversed = [list(reversed(h)) for h in bottom_holes]
        bottom_face_id = self.add_planar_face(bottom_reversed, neg_n, bottom_holes_reversed)

        # Side faces - connect each edge of outline to corresponding bottom edge
        side_face_ids = self._build_side_faces(outline_3d, bottom_outline, n)

        # Side faces for holes (inside surfaces)
        if holes_3d and bottom_holes:
            for hole_top, hole_bot in zip(holes_3d, bottom_holes):
                # Hole sides face inward, so reverse winding
                hole_sides = self._build_side_faces(hole_bot, hole_top, neg_n)
                side_face_ids.extend(hole_sides)

        all_faces = [top_face_id, bottom_face_id] + side_face_ids
        shell_id = self.closed_shell(all_faces)
        return self.manifold_solid_brep(shell_id)

    def _build_side_faces(self, top_verts, bottom_verts, top_normal):
        """Build side faces connecting top and bottom polygon outlines."""
        n_verts = len(top_verts)
        face_ids = []
        for i in range(n_verts):
            j = (i + 1) % n_verts
            # Quad: top[i], top[j], bottom[j], bottom[i]
            quad = [top_verts[i], top_verts[j], bottom_verts[j], bottom_verts[i]]

            # Compute face normal (outward from the solid)
            edge1 = _sub(quad[1], quad[0])
            edge2 = _sub(quad[3], quad[0])
            face_normal = _normalize(_cross(edge1, edge2))

            face_id = self.add_planar_face(quad, face_normal)
            face_ids.append(face_id)
        return face_ids

    def _build_side_faces_mixed(self, top_edges_3d, bottom_edges_3d, top_normal):
        """Build side faces for mixed line+arc edges.

        For each corresponding top/bottom edge pair:
        - Line edge -> PLANE side face (quad)
        - Arc edge -> CYLINDRICAL_SURFACE side face

        Uses _get_or_create_arc_edge / _get_or_create_line_edge so that
        all edges are shared with the top/bottom faces (watertight shell).

        Args:
            top_edges_3d: list of edge dicts (type, start, end, and for arcs: center, axis, ref_dir, radius)
            bottom_edges_3d: list of edge dicts (same structure, offset from top)
            top_normal: outward normal of the top face (used for extrusion direction)

        Returns:
            list of face entity IDs
        """
        face_ids = []
        for top_e, bot_e in zip(top_edges_3d, bottom_edges_3d):
            # Skip degenerate edges
            d = _sub(top_e['end'], top_e['start'])
            if math.sqrt(_dot(d, d)) < 1e-12:
                continue

            if top_e['type'] == 'bspline':
                # B-spline side face: tessellated as planar quads between
                # consecutive sample points (ruled surface approximation)
                top_pts = top_e['sample_points']
                bot_pts = bot_e['sample_points']
                for k in range(len(top_pts) - 1):
                    quad = [top_pts[k], top_pts[k + 1],
                            bot_pts[k + 1], bot_pts[k]]
                    edge1 = _sub(quad[1], quad[0])
                    edge2 = _sub(quad[3], quad[0])
                    face_normal = _normalize(_cross(edge1, edge2))
                    face_id = self.add_planar_face(quad, face_normal)
                    face_ids.append(face_id)
            elif top_e['type'] == 'arc':
                # Cylindrical side face — manually built to reuse cached edges
                n = _normalize(top_normal)
                cyl_center = top_e['center']
                radius = top_e['radius']
                arc_ccw = top_e.get('ccw', True)
                ref = _normalize(_sub(top_e['start'], cyl_center))

                surf_id = self.cylindrical_surface(cyl_center, n, ref, radius)

                # Top arc: top_e start -> top_e end (reuses cached edge from top face)
                ec_top, top_same = self._get_or_create_arc_edge(
                    top_e['start'], top_e['end'],
                    top_e['center'], top_e['axis'], top_e['ref_dir'], radius,
                    ccw=arc_ccw
                )
                # Bottom arc: bot_e start -> bot_e end (reuses cached edge from bottom face)
                ec_bot, bot_same = self._get_or_create_arc_edge(
                    bot_e['start'], bot_e['end'],
                    bot_e['center'], bot_e['axis'], bot_e['ref_dir'], radius,
                    ccw=arc_ccw
                )
                # Axial lines connecting top to bottom (shared with adjacent side faces)
                ec_right, right_same = self._get_or_create_line_edge(top_e['end'], bot_e['end'])
                ec_left, left_same = self._get_or_create_line_edge(bot_e['start'], top_e['start'])

                # Loop: top_start->top_end (arc), top_end->bot_end (line),
                #        bot_end->bot_start (arc reversed), bot_start->top_start (line)
                oe_top = self.oriented_edge(ec_top, top_same)
                oe_right = self.oriented_edge(ec_right, right_same)
                oe_bot = self.oriented_edge(ec_bot, not bot_same)  # reversed
                oe_left = self.oriented_edge(ec_left, left_same)

                loop_id = self.edge_loop([oe_top, oe_right, oe_bot, oe_left])
                bound_id = self.face_outer_bound(loop_id, True)
                # CCW arc = convex corner, cylinder outward = solid outward → True
                # CW arc = concave corner, cylinder outward = solid inward → False
                face_id = self.advanced_face([bound_id], surf_id, arc_ccw)
                face_ids.append(face_id)
            else:
                # Planar side face (quad)
                quad = [top_e['start'], top_e['end'], bot_e['end'], bot_e['start']]
                edge1 = _sub(quad[1], quad[0])
                edge2 = _sub(quad[3], quad[0])
                face_normal = _normalize(_cross(edge1, edge2))
                face_id = self.add_planar_face(quad, face_normal)
                face_ids.append(face_id)
        return face_ids

    def _build_circle_hole_faces(self, center_top, center_bot, radius, normal):
        """Build faces for a full-circle hole through the PCB.

        Splits the circle into 2 semicircular arcs to avoid seam issues.

        Returns:
            (top_loop_id, bottom_loop_id, [side_face_ids])
        """
        n = _normalize(normal)
        ref_dir = self._make_ref_dir(n)
        # Compute perpendicular to both normal and ref_dir
        perp = _normalize(_cross(n, ref_dir))

        # Two points on the circle (diametrically opposite)
        t1 = _add(center_top, _scale(ref_dir, radius))
        t2 = _add(center_top, _scale(ref_dir, -radius))
        b1 = _add(center_bot, _scale(ref_dir, radius))
        b2 = _add(center_bot, _scale(ref_dir, -radius))

        # Top loop: two semicircular arcs (t1->t2 and t2->t1)
        circ_top = self.circle(center_top, n, ref_dir, radius)
        vt1 = self.vertex_point(t1)
        vt2 = self.vertex_point(t2)
        ec_top_1 = self.edge_curve(vt1, vt2, circ_top, True)   # CCW first half
        ec_top_2 = self.edge_curve(vt2, vt1, circ_top, True)   # CCW second half

        oe_top_1 = self.oriented_edge(ec_top_1, True)
        oe_top_2 = self.oriented_edge(ec_top_2, True)
        top_loop_id = self.edge_loop([oe_top_1, oe_top_2])

        # Bottom loop: two semicircular arcs (reversed winding for bottom face)
        circ_bot = self.circle(center_bot, n, ref_dir, radius)
        vb1 = self.vertex_point(b1)
        vb2 = self.vertex_point(b2)
        ec_bot_1 = self.edge_curve(vb1, vb2, circ_bot, True)
        ec_bot_2 = self.edge_curve(vb2, vb1, circ_bot, True)

        oe_bot_1 = self.oriented_edge(ec_bot_1, False)
        oe_bot_2 = self.oriented_edge(ec_bot_2, False)
        bottom_loop_id = self.edge_loop([oe_bot_1, oe_bot_2])

        # Wall: 2 cylindrical patches connecting top arcs to bottom arcs
        # Each patch: top_arc, axial_line, bottom_arc(reversed), axial_line(reversed)
        side_face_ids = []

        # Axial line edges (shared between the two wall patches only).
        # Create directly instead of via _get_or_create_line_edge to avoid
        # polluting the edge cache — outer side faces must not reuse these.
        dir_ax1 = _sub(b1, t1)
        line_ax1 = self.line(t1, dir_ax1)
        ec_ax1 = self.edge_curve(vt1, vb1, line_ax1, True)
        dir_ax2 = _sub(b2, t2)
        line_ax2 = self.line(t2, dir_ax2)
        ec_ax2 = self.edge_curve(vt2, vb2, line_ax2, True)

        # Cylinder surface for the wall (axis = normal, center = center_top works for both)
        # Actually use center on the axis line (doesn't matter for cylinder definition)
        cyl_surf = self.cylindrical_surface(center_top, n, ref_dir, radius)

        # Patch 1: t1->t2 (top arc), t2->b2 (line), b2->b1 (bottom arc reversed), b1->t1 (line)
        oe_p1_arc_t = self.oriented_edge(ec_top_1, True)      # t1->t2
        oe_p1_line_r = self.oriented_edge(ec_ax2, True)        # t2->b2
        oe_p1_arc_b = self.oriented_edge(ec_bot_1, False)      # b2->b1 (reverse of b1->b2)
        oe_p1_line_l = self.oriented_edge(ec_ax1, False)       # b1->t1 (reverse of t1->b1)
        loop_p1 = self.edge_loop([oe_p1_arc_t, oe_p1_line_r, oe_p1_arc_b, oe_p1_line_l])
        bound_p1 = self.face_outer_bound(loop_p1, True)
        face_p1 = self.advanced_face([bound_p1], cyl_surf, False)  # inner wall faces inward
        side_face_ids.append(face_p1)

        # Patch 2: t2->t1 (top arc), t1->b1 (line), b1->b2 (bottom arc reversed), b2->t2 (line)
        oe_p2_arc_t = self.oriented_edge(ec_top_2, True)       # t2->t1
        oe_p2_line_r = self.oriented_edge(ec_ax1, True)        # t1->b1
        oe_p2_arc_b = self.oriented_edge(ec_bot_2, False)      # b1->b2 (reverse of b2->b1)
        oe_p2_line_l = self.oriented_edge(ec_ax2, False)       # b2->t2 (reverse of t2->b2)
        loop_p2 = self.edge_loop([oe_p2_arc_t, oe_p2_line_r, oe_p2_arc_b, oe_p2_line_l])
        bound_p2 = self.face_outer_bound(loop_p2, True)
        face_p2 = self.advanced_face([bound_p2], cyl_surf, False)
        side_face_ids.append(face_p2)

        return top_loop_id, bottom_loop_id, side_face_ids

    def build_flat_solid_mixed(self, top_edges_3d, normal, thickness,
                                hole_data=None):
        """
        Build a flat solid using mixed line+arc edges for exact geometry.

        Args:
            top_edges_3d: list of edge dicts for the outer boundary
                         (type, start, end, and for arcs: center, axis, ref_dir, radius)
            normal: outward surface normal of the top face
            thickness: extrusion distance along -normal
            hole_data: list of hole descriptors, each is one of:
                       ('circle', (cx_top, cy_top, cz_top), (cx_bot, cy_bot, cz_bot), radius)
                       ('polygon', [edge_dicts_3d])

        Returns:
            MANIFOLD_SOLID_BREP entity ID
        """
        n = _normalize(normal)
        offset = _scale(n, -thickness)

        # Build bottom edges (offset from top)
        bottom_edges_3d = []
        for e in top_edges_3d:
            be = dict(e)
            be['start'] = _add(e['start'], offset)
            be['end'] = _add(e['end'], offset)
            if e['type'] == 'arc' and e.get('center'):
                be['center'] = _add(e['center'], offset)
            bottom_edges_3d.append(be)

        # Reverse bottom edges for opposite winding
        bottom_edges_reversed = []
        for e in reversed(bottom_edges_3d):
            re_e = dict(e)
            re_e['start'] = e['end']
            re_e['end'] = e['start']
            # Flip arc sense: CCW A→B becomes CW B→A (same physical arc)
            if e['type'] == 'arc':
                re_e['ccw'] = not e.get('ccw', True)
            bottom_edges_reversed.append(re_e)

        # Process holes
        top_hole_loop_ids = []
        bottom_hole_loop_ids = []
        all_side_face_ids = []

        if hole_data:
            for hd in hole_data:
                if hd[0] == 'circle':
                    _, center_top, center_bot, radius = hd
                    top_loop, bot_loop, cyl_sides = self._build_circle_hole_faces(
                        center_top, center_bot, radius, n
                    )
                    top_hole_loop_ids.append(top_loop)
                    bottom_hole_loop_ids.append(bot_loop)
                    all_side_face_ids.extend(cyl_sides)
                else:
                    # 'polygon' hole with tagged edges
                    _, hole_top_edges = hd
                    # Build bottom hole edges
                    hole_bot_edges = []
                    for e in hole_top_edges:
                        be = dict(e)
                        be['start'] = _add(e['start'], offset)
                        be['end'] = _add(e['end'], offset)
                        if e['type'] == 'arc' and e.get('center'):
                            be['center'] = _add(e['center'], offset)
                        hole_bot_edges.append(be)

                    # Hole side faces (inward-facing)
                    neg_n = _scale(n, -1.0)
                    hole_sides = self._build_side_faces_mixed(
                        hole_bot_edges, hole_top_edges, neg_n
                    )
                    all_side_face_ids.extend(hole_sides)

                    # Hole loops for top and bottom faces
                    top_hole_loop_id = self._make_mixed_loop(hole_top_edges)
                    top_hole_loop_ids.append(top_hole_loop_id)

                    hole_bot_reversed = []
                    for e in reversed(hole_bot_edges):
                        re_e = dict(e)
                        re_e['start'] = e['end']
                        re_e['end'] = e['start']
                        hole_bot_reversed.append(re_e)
                    bottom_hole_loop_id = self._make_mixed_loop(hole_bot_reversed)
                    bottom_hole_loop_ids.append(bottom_hole_loop_id)

        # Top face
        top_face_id = self.add_planar_face_mixed(
            top_edges_3d, n, top_hole_loop_ids if top_hole_loop_ids else None
        )

        # Bottom face (reversed winding, -normal)
        neg_n = _scale(n, -1.0)
        bottom_face_id = self.add_planar_face_mixed(
            bottom_edges_reversed, neg_n,
            bottom_hole_loop_ids if bottom_hole_loop_ids else None
        )

        # Outer side faces
        outer_side_ids = self._build_side_faces_mixed(top_edges_3d, bottom_edges_3d, n)
        all_side_face_ids.extend(outer_side_ids)

        all_faces = [top_face_id, bottom_face_id] + all_side_face_ids
        shell_id = self.closed_shell(all_faces)
        return self.manifold_solid_brep(shell_id)

    def _bend_faces(self, inner_corners, outer_corners, cyl_origin, cyl_axis,
                    cyl_ref, inner_radius, outer_radius, end_cap_pairs):
        """
        Build faces for a bend zone. Returns list of face IDs.

        The solid has 6 faces sharing 12 edges:
          - Inner cylindrical face (radius R)
          - Outer cylindrical face (radius R + thickness)
          - 2 end cap faces (planar, radial cross-sections)
          - 2 side faces (planar annular sectors perpendicular to axis)

        Corner layout (inner and outer have same topology):
            p3 ---arc_top--- p2
            |                 |
          axial_left      axial_right
            |                 |
            p0 ---arc_bot--- p1
        """
        ip0, ip1, ip2, ip3 = inner_corners
        op0, op1, op2, op3 = outer_corners

        # --- Vertices (8 total) ---
        vi0 = self.vertex_point(ip0)
        vi1 = self.vertex_point(ip1)
        vi2 = self.vertex_point(ip2)
        vi3 = self.vertex_point(ip3)
        vo0 = self.vertex_point(op0)
        vo1 = self.vertex_point(op1)
        vo2 = self.vertex_point(op2)
        vo3 = self.vertex_point(op3)

        # --- Arc circle centers ---
        along_bot = _dot(_sub(ip0, cyl_origin), cyl_axis)
        along_top = _dot(_sub(ip3, cyl_origin), cyl_axis)
        center_bot = _add(cyl_origin, _scale(cyl_axis, along_bot))
        center_top = _add(cyl_origin, _scale(cyl_axis, along_top))

        # --- 12 shared edges ---
        # 4 arc edges (circle curves on cylindrical surfaces)
        circ_inner_bot = self.circle(center_bot, cyl_axis, cyl_ref, inner_radius)
        circ_inner_top = self.circle(center_top, cyl_axis, cyl_ref, inner_radius)
        circ_outer_bot = self.circle(center_bot, cyl_axis, cyl_ref, outer_radius)
        circ_outer_top = self.circle(center_top, cyl_axis, cyl_ref, outer_radius)

        ec_arc_ib = self.edge_curve(vi0, vi1, circ_inner_bot, True)   # inner bottom: CCW
        ec_arc_it = self.edge_curve(vi2, vi3, circ_inner_top, False)  # inner top: CW (v2→v3)
        ec_arc_ob = self.edge_curve(vo0, vo1, circ_outer_bot, True)   # outer bottom: CCW
        ec_arc_ot = self.edge_curve(vo2, vo3, circ_outer_top, False)  # outer top: CW (v2→v3)

        # 4 axial line edges (along cylinder axis, shared between cyl faces & end caps)
        ec_ax_i_left, _ = self._get_or_create_line_edge(ip3, ip0)    # inner left
        ec_ax_i_right, _ = self._get_or_create_line_edge(ip1, ip2)   # inner right
        ec_ax_o_left, _ = self._get_or_create_line_edge(op3, op0)    # outer left
        ec_ax_o_right, _ = self._get_or_create_line_edge(op1, op2)   # outer right

        # 4 radial line edges (connecting inner to outer, shared between end caps & side faces)
        ec_rad_00, _ = self._get_or_create_line_edge(ip0, op0)  # at theta_min, along_min
        ec_rad_11, _ = self._get_or_create_line_edge(ip1, op1)  # at theta_max, along_min
        ec_rad_22, _ = self._get_or_create_line_edge(ip2, op2)  # at theta_max, along_max
        ec_rad_33, _ = self._get_or_create_line_edge(ip3, op3)  # at theta_min, along_max

        # Helper to get oriented edge with correct direction from edge cache
        # --- Face 1: Inner cylindrical (face normal inward = same_sense False) ---
        inner_surf = self.cylindrical_surface(cyl_origin, cyl_axis, cyl_ref, inner_radius)
        oe_ib_fwd = self.oriented_edge(ec_arc_ib, True)     # i0→i1 CCW
        oe_ir_fwd = self.oriented_edge(ec_ax_i_right, True)  # i1→i2
        oe_it_fwd = self.oriented_edge(ec_arc_it, True)      # i2→i3 (edge is CW, oriented .T.)
        oe_il_fwd = self.oriented_edge(ec_ax_i_left, True)   # i3→i0
        inner_loop = self.edge_loop([oe_ib_fwd, oe_ir_fwd, oe_it_fwd, oe_il_fwd])
        inner_bound = self.face_outer_bound(inner_loop, True)
        inner_face = self.advanced_face([inner_bound], inner_surf, False)

        # --- Face 2: Outer cylindrical (face normal outward = same_sense True) ---
        outer_surf = self.cylindrical_surface(cyl_origin, cyl_axis, cyl_ref, outer_radius)
        oe_ob_fwd = self.oriented_edge(ec_arc_ob, True)      # o0→o1 CCW
        oe_or_fwd = self.oriented_edge(ec_ax_o_right, True)   # o1→o2
        oe_ot_fwd = self.oriented_edge(ec_arc_ot, True)       # o2→o3 (edge is CW, oriented .T.)
        oe_ol_fwd = self.oriented_edge(ec_ax_o_left, True)    # o3→o0
        outer_loop = self.edge_loop([oe_ob_fwd, oe_or_fwd, oe_ot_fwd, oe_ol_fwd])
        outer_bound = self.face_outer_bound(outer_loop, True)
        outer_face = self.advanced_face([outer_bound], outer_surf, True)

        # --- Face 3: Start end cap (at theta_min): i0, o0, o3, i3 ---
        sc_e1 = _sub(op0, ip0)
        sc_e2 = _sub(ip3, ip0)
        sc_normal = _normalize(_cross(sc_e1, sc_e2))
        start_surf = self.plane(ip0, sc_normal)
        oe_sc0 = self.oriented_edge(ec_rad_00, True)          # i0→o0
        oe_sc1 = self.oriented_edge(ec_ax_o_left, False)      # o0→o3 (reverse of o3→o0)
        oe_sc2 = self.oriented_edge(ec_rad_33, False)         # o3→i3 (reverse of i3→o3)
        # ec_ax_i_left was created as i3→i0; loop needs i3→i0 = forward
        oe_sc3 = self.oriented_edge(ec_ax_i_left, True)       # i3→i0 (forward)
        sc_loop = self.edge_loop([oe_sc0, oe_sc1, oe_sc2, oe_sc3])
        sc_bound = self.face_outer_bound(sc_loop, True)
        start_face = self.advanced_face([sc_bound], start_surf, True)

        # --- Face 4: End cap (at theta_max): i1, i2, o2, o1 ---
        ec_e1 = _sub(ip2, ip1)
        ec_e2 = _sub(op1, ip1)
        ec_normal = _normalize(_cross(ec_e1, ec_e2))
        end_surf = self.plane(ip1, ec_normal)
        oe_ec0 = self.oriented_edge(ec_ax_i_right, True)      # i1→i2
        oe_ec1 = self.oriented_edge(ec_rad_22, True)           # i2→o2
        oe_ec2 = self.oriented_edge(ec_ax_o_right, False)      # o2→o1 (reverse of o1→o2)
        oe_ec3 = self.oriented_edge(ec_rad_11, False)          # o1→i1 (reverse of i1→o1)
        ec_loop = self.edge_loop([oe_ec0, oe_ec1, oe_ec2, oe_ec3])
        ec_bound = self.face_outer_bound(ec_loop, True)
        end_face = self.advanced_face([ec_bound], end_surf, True)

        # --- Face 5: Bottom side (at along_min): i0, i1, o1, o0 ---
        # This is an annular sector face with arc edges on inner/outer radii
        bs_e1 = _sub(ip1, ip0)
        bs_e2 = _sub(op0, ip0)
        bs_normal = _normalize(_cross(bs_e1, bs_e2))
        bot_surf = self.plane(ip0, bs_normal)
        oe_bs0 = self.oriented_edge(ec_arc_ib, True)          # i0→i1 (inner arc, shared)
        oe_bs1 = self.oriented_edge(ec_rad_11, True)           # i1→o1
        oe_bs2 = self.oriented_edge(ec_arc_ob, False)          # o1→o0 (outer arc reversed)
        oe_bs3 = self.oriented_edge(ec_rad_00, False)          # o0→i0 (reverse of i0→o0)
        bs_loop = self.edge_loop([oe_bs0, oe_bs1, oe_bs2, oe_bs3])
        bs_bound = self.face_outer_bound(bs_loop, True)
        bot_face = self.advanced_face([bs_bound], bot_surf, True)

        # --- Face 6: Top side (at along_max): i3, o3, o2, i2 ---
        ts_e1 = _sub(op3, ip3)
        ts_e2 = _sub(ip2, ip3)
        ts_normal = _normalize(_cross(ts_e1, ts_e2))
        top_surf = self.plane(ip3, ts_normal)
        oe_ts0 = self.oriented_edge(ec_rad_33, True)           # i3→o3
        oe_ts1 = self.oriented_edge(ec_arc_ot, False)          # o3→o2 (reverse: edge is o2→o3)
        oe_ts2 = self.oriented_edge(ec_rad_22, False)          # o2→i2 (reverse of i2→o2)
        # ec_arc_it is EDGE_CURVE(vi2, vi3, circle, False). Forward = v2→v3.
        # Loop is i3→o3→o2→i2→i3. Last step i2→i3 = forward of ec_arc_it.
        oe_ts3 = self.oriented_edge(ec_arc_it, True)           # i2→i3 (forward of CW edge)
        ts_loop = self.edge_loop([oe_ts0, oe_ts1, oe_ts2, oe_ts3])
        ts_bound = self.face_outer_bound(ts_loop, True)
        top_face = self.advanced_face([ts_bound], top_surf, True)

        return [inner_face, outer_face, start_face, end_face, bot_face, top_face]

    def build_tessellated_solid(self, vertices, faces):
        """
        Build a MANIFOLD_SOLID_BREP from a triangle mesh.

        Args:
            vertices: list of (x, y, z) tuples
            faces: list of (i0, i1, i2) index tuples (triangles)

        Returns:
            MANIFOLD_SOLID_BREP entity ID
        """
        face_ids = []
        for i0, i1, i2 in faces:
            p0 = vertices[i0]
            p1 = vertices[i1]
            p2 = vertices[i2]

            # Compute face normal
            e1 = _sub(p1, p0)
            e2 = _sub(p2, p0)
            n = _cross(e1, e2)
            ln = math.sqrt(n[0]**2 + n[1]**2 + n[2]**2)
            if ln < 1e-15:
                continue  # degenerate triangle
            n = (n[0]/ln, n[1]/ln, n[2]/ln)

            # Build vertices, edges, face
            v0 = self.vertex_point(p0)
            v1 = self.vertex_point(p1)
            v2 = self.vertex_point(p2)

            ec01, _ = self._get_or_create_line_edge(p0, p1)
            ec12, _ = self._get_or_create_line_edge(p1, p2)
            ec20, _ = self._get_or_create_line_edge(p2, p0)

            oe0 = self.oriented_edge(ec01, True)
            oe1 = self.oriented_edge(ec12, True)
            oe2 = self.oriented_edge(ec20, True)

            loop = self.edge_loop([oe0, oe1, oe2])
            bound = self.face_outer_bound(loop, True)
            surf = self.plane(p0, n)
            face_id = self.advanced_face([bound], surf, True)
            face_ids.append(face_id)

        if not face_ids:
            return None

        shell_id = self.closed_shell(face_ids)
        return self.manifold_solid_brep(shell_id)
