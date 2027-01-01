"""
Pure-Python STEP AP214 file writer for flex PCB geometry.

Writes B-Rep (Boundary Representation) STEP files directly — no external
dependencies. Supports PLANE and CYLINDRICAL_SURFACE geometry, which is
all that's needed for flat + bent flex PCB regions.

Each solid is a MANIFOLD_SOLID_BREP containing an ADVANCED_BREP_SHAPE_REPRESENTATION.
Multiple named bodies share a single shape representation.
"""

import math
from datetime import datetime

try:
    from .vectors import _round_pt, _normalize, _dot, _sub
    from .step_solids import SolidBuilder
    from .step_embed import StepEmbedder
except ImportError:
    from vectors import _round_pt, _normalize, _dot, _sub
    from step_solids import SolidBuilder
    from step_embed import StepEmbedder


class StepWriter(SolidBuilder, StepEmbedder):
    """
    Builds STEP AP214 files from B-Rep geometry.

    Usage:
        w = StepWriter()
        brep_id = w.build_flat_solid(outline_3d, holes_3d, normal, thickness)
        w.add_body(brep_id, "FLEX_PCB")
        w.write("output.step")
    """

    def __init__(self):
        self._next_id = 1
        self._entities = []  # list of (id, step_text)

        # Dedup caches: key -> entity_id
        self._point_cache = {}      # _round_pt(coords) -> id
        self._direction_cache = {}   # _round_pt(normalized) -> id
        self._vertex_cache = {}      # point_id -> vertex_id
        self._edge_cache = {}        # frozenset((v1_id, v2_id)) -> (ec_id, start_v, end_v)

        # Bodies: list of (brep_id, name)
        self._bodies = []

        # Embedded sub-assemblies: list of (shape_rep_brep_ids, name, placement_axis_id)
        # Each entry creates a child PRODUCT positioned via REPRESENTATION_RELATIONSHIP
        self._sub_assemblies = []

    # -----------------------------------------------------------------
    # Entity ID management
    # -----------------------------------------------------------------

    def _new_id(self):
        eid = self._next_id
        self._next_id += 1
        return eid

    def _add(self, text):
        """Add entity, return its ID."""
        eid = self._new_id()
        self._entities.append((eid, text))
        return eid

    # -----------------------------------------------------------------
    # Low-level STEP entities (with dedup where appropriate)
    # -----------------------------------------------------------------

    def cartesian_point(self, coords):
        """CARTESIAN_POINT with dedup on rounded coordinates."""
        key = _round_pt(coords)
        if key in self._point_cache:
            return self._point_cache[key]
        vals = ",".join(f"{v:.10g}" for v in key)
        eid = self._add(f"CARTESIAN_POINT('',(  {vals}))")
        self._point_cache[key] = eid
        return eid

    def direction(self, vec):
        """DIRECTION with dedup on normalized+rounded vector.

        Components smaller than 1e-5 are snapped to zero to prevent
        floating-point noise from creating distinct direction entities
        for what is logically the same vector.
        """
        n = _normalize(vec)
        # Snap near-zero components to exactly 0 for clean dedup
        cleaned = tuple(0.0 if abs(c) < 1e-5 else c for c in n)
        # Re-normalize after snapping (in case snapping changed length)
        cleaned = _normalize(cleaned)
        key = _round_pt(cleaned)
        if key in self._direction_cache:
            return self._direction_cache[key]
        vals = ",".join(f"{v:.10g}" for v in key)
        eid = self._add(f"DIRECTION('',(  {vals}))")
        self._direction_cache[key] = eid
        return eid

    def vector(self, dir_id, magnitude):
        """VECTOR entity."""
        return self._add(f"VECTOR('',#{dir_id},{magnitude:.10g})")

    def axis2_placement_3d(self, origin, axis=None, ref_dir=None):
        """AXIS2_PLACEMENT_3D. axis = Z direction, ref_dir = X direction."""
        pt_id = self.cartesian_point(origin)
        if axis is None:
            axis = (0.0, 0.0, 1.0)
        if ref_dir is None:
            ref_dir = (1.0, 0.0, 0.0)
        ax_id = self.direction(axis)
        ref_id = self.direction(ref_dir)
        return self._add(f"AXIS2_PLACEMENT_3D('',#{pt_id},#{ax_id},#{ref_id})")

    def line(self, origin, direction):
        """LINE entity through origin in direction."""
        pt_id = self.cartesian_point(origin)
        dir_id = self.direction(direction)
        vec_id = self.vector(dir_id, 1.0)
        return self._add(f"LINE('',#{pt_id},#{vec_id})")

    def circle(self, center, axis, ref_dir, radius):
        """CIRCLE entity."""
        ax_id = self.axis2_placement_3d(center, axis, ref_dir)
        return self._add(f"CIRCLE('',#{ax_id},{radius:.10g})")

    def b_spline_curve(self, degree, control_point_ids, knot_multiplicities,
                       knots, form=".UNSPECIFIED."):
        """Create a B_SPLINE_CURVE_WITH_KNOTS entity.

        Args:
            degree: Polynomial degree (1 for polyline, 3 for cubic)
            control_point_ids: List of CARTESIAN_POINT entity IDs
            knot_multiplicities: Multiplicity of each knot
            knots: Knot values
            form: Curve form (.UNSPECIFIED., .POLYLINE_FORM., etc.)

        Returns:
            Entity ID of the B_SPLINE_CURVE_WITH_KNOTS
        """
        cp_refs = ",".join(f"#{cid}" for cid in control_point_ids)
        mults = ",".join(str(m) for m in knot_multiplicities)
        knot_vals = ",".join(f"{k:.10g}" for k in knots)
        return self._add(
            f"B_SPLINE_CURVE_WITH_KNOTS('',{degree},({cp_refs}),{form},"
            f".F.,.F.,.F.,({mults}),({knot_vals}),.UNSPECIFIED.)"
        )

    def plane(self, origin, normal, ref_dir=None):
        """PLANE surface."""
        if ref_dir is None:
            ref_dir = self._make_ref_dir(normal)
        ax_id = self.axis2_placement_3d(origin, normal, ref_dir)
        return self._add(f"PLANE('',#{ax_id})")

    def cylindrical_surface(self, origin, axis, ref_dir, radius):
        """CYLINDRICAL_SURFACE."""
        ax_id = self.axis2_placement_3d(origin, axis, ref_dir)
        return self._add(f"CYLINDRICAL_SURFACE('',#{ax_id},{radius:.10g})")

    def vertex_point(self, point_3d):
        """VERTEX_POINT with dedup per cartesian point."""
        pt_id = self.cartesian_point(point_3d)
        if pt_id in self._vertex_cache:
            return self._vertex_cache[pt_id]
        eid = self._add(f"VERTEX_POINT('',#{pt_id})")
        self._vertex_cache[pt_id] = eid
        return eid

    def edge_curve(self, v1_id, v2_id, curve_id, same_sense=True):
        """EDGE_CURVE."""
        sense = ".T." if same_sense else ".F."
        return self._add(f"EDGE_CURVE('',#{v1_id},#{v2_id},#{curve_id},{sense})")

    def oriented_edge(self, edge_id, orientation=True):
        """ORIENTED_EDGE."""
        orient = ".T." if orientation else ".F."
        return self._add(f"ORIENTED_EDGE('',*,*,#{edge_id},{orient})")

    def edge_loop(self, oriented_edge_ids):
        """EDGE_LOOP from list of oriented edge IDs."""
        refs = ",".join(f"#{eid}" for eid in oriented_edge_ids)
        return self._add(f"EDGE_LOOP('',({refs}))")

    def face_outer_bound(self, loop_id, orientation=True):
        """FACE_OUTER_BOUND."""
        orient = ".T." if orientation else ".F."
        return self._add(f"FACE_OUTER_BOUND('',#{loop_id},{orient})")

    def face_bound(self, loop_id, orientation=True):
        """FACE_BOUND (for holes)."""
        orient = ".T." if orientation else ".F."
        return self._add(f"FACE_BOUND('',#{loop_id},{orient})")

    def advanced_face(self, bound_ids, surface_id, same_sense=True):
        """ADVANCED_FACE."""
        refs = ",".join(f"#{bid}" for bid in bound_ids)
        sense = ".T." if same_sense else ".F."
        return self._add(f"ADVANCED_FACE('',({refs}),#{surface_id},{sense})")

    def closed_shell(self, face_ids):
        """CLOSED_SHELL."""
        refs = ",".join(f"#{fid}" for fid in face_ids)
        return self._add(f"CLOSED_SHELL('',({refs}))")

    def manifold_solid_brep(self, shell_id):
        """MANIFOLD_SOLID_BREP."""
        return self._add(f"MANIFOLD_SOLID_BREP('',#{shell_id})")

    # -----------------------------------------------------------------
    # Helper: compute a ref_dir perpendicular to a given normal
    # -----------------------------------------------------------------

    def _make_ref_dir(self, normal):
        """Find a vector perpendicular to normal for use as ref_direction."""
        n = _normalize(normal)
        # Pick the axis least aligned with normal
        if abs(n[0]) <= abs(n[1]) and abs(n[0]) <= abs(n[2]):
            candidate = (1.0, 0.0, 0.0)
        elif abs(n[1]) <= abs(n[2]):
            candidate = (0.0, 1.0, 0.0)
        else:
            candidate = (0.0, 0.0, 1.0)
        # Gram-Schmidt
        d = _dot(candidate, n)
        ref = (candidate[0] - d*n[0], candidate[1] - d*n[1], candidate[2] - d*n[2])
        return _normalize(ref)

    # -----------------------------------------------------------------
    # High-level: planar face from polygon
    # -----------------------------------------------------------------

    def add_planar_face(self, vertices_3d, normal, holes_3d=None):
        """
        Build an ADVANCED_FACE on a PLANE from a 3D polygon.

        Args:
            vertices_3d: list of (x,y,z) tuples defining the outer boundary
            normal: face normal (x,y,z)
            holes_3d: optional list of hole polygons [[(x,y,z),...], ...]

        Returns:
            face entity ID
        """
        surface_id = self.plane(vertices_3d[0], normal)
        outer_loop_id = self._make_line_loop(vertices_3d)
        outer_bound_id = self.face_outer_bound(outer_loop_id, True)

        bound_ids = [outer_bound_id]
        if holes_3d:
            for hole in holes_3d:
                hole_loop_id = self._make_line_loop(hole)
                hole_bound_id = self.face_bound(hole_loop_id, False)
                bound_ids.append(hole_bound_id)

        return self.advanced_face(bound_ids, surface_id, True)

    def _get_or_create_line_edge(self, p1, p2):
        """Get or create a shared LINE EDGE_CURVE between two points.

        Returns (edge_curve_id, same_direction) where same_direction is True
        if the edge goes from p1 to p2, False if it goes from p2 to p1.
        """
        v1 = self.vertex_point(p1)
        v2 = self.vertex_point(p2)
        key = frozenset((v1, v2))
        if key in self._edge_cache:
            ec_id, start_v, _ = self._edge_cache[key]
            return ec_id, (start_v == v1)
        direction = _sub(p2, p1)
        line_id = self.line(p1, direction)
        ec_id = self.edge_curve(v1, v2, line_id, True)
        self._edge_cache[key] = (ec_id, v1, v2)
        return ec_id, True

    def _make_line_loop(self, vertices_3d):
        """Make an EDGE_LOOP of LINE edges connecting sequential vertices."""
        n = len(vertices_3d)
        oriented_edges = []
        for i in range(n):
            p1 = vertices_3d[i]
            p2 = vertices_3d[(i + 1) % n]
            direction = _sub(p2, p1)
            length = math.sqrt(_dot(direction, direction))
            if length < 1e-12:
                continue
            ec_id, same_dir = self._get_or_create_line_edge(p1, p2)
            oe_id = self.oriented_edge(ec_id, same_dir)
            oriented_edges.append(oe_id)
        return self.edge_loop(oriented_edges)

    # -----------------------------------------------------------------
    # Arc edge creation + mixed loops (line + arc)
    # -----------------------------------------------------------------

    def _get_or_create_arc_edge(self, p1, p2, center_3d, axis, ref_dir, radius,
                                ccw=True):
        """Get or create a shared CIRCLE EDGE_CURVE between two points.

        Args:
            ccw: If True, the arc from p1 to p2 goes CCW (same_sense=True).
                 If False, the arc goes CW (same_sense=False).

        Returns (edge_curve_id, same_direction) where same_direction is True
        if the edge goes from p1 to p2.
        """
        v1 = self.vertex_point(p1)
        v2 = self.vertex_point(p2)
        key = frozenset((v1, v2))
        if key in self._edge_cache:
            ec_id, start_v, _ = self._edge_cache[key]
            return ec_id, (start_v == v1)
        circ_id = self.circle(center_3d, axis, ref_dir, radius)
        ec_id = self.edge_curve(v1, v2, circ_id, ccw)
        self._edge_cache[key] = (ec_id, v1, v2)
        return ec_id, True

    def _get_or_create_bspline_edge(self, p1, p2, interior_points_3d):
        """Get or create a B_SPLINE_CURVE_WITH_KNOTS EDGE_CURVE.

        Creates a degree-1 (polyline) B-spline through the given 3D points.
        The first point must equal p1 and the last must equal p2.

        Args:
            p1: start point (x, y, z)
            p2: end point (x, y, z)
            interior_points_3d: list of (x, y, z) points INCLUDING p1 and p2

        Returns (edge_curve_id, same_direction) where same_direction is True
        if the edge goes from p1 to p2.
        """
        v1 = self.vertex_point(p1)
        v2 = self.vertex_point(p2)
        key = frozenset((v1, v2))
        if key in self._edge_cache:
            ec_id, start_v, _ = self._edge_cache[key]
            return ec_id, (start_v == v1)

        # Create control points (all sample points)
        cp_ids = [self.cartesian_point(pt) for pt in interior_points_3d]
        n_pts = len(cp_ids)

        # Degree 1 B-spline (polyline): knots are chord-length parameterized
        # Knot multiplicities: 2 at each end, 1 in the middle
        if n_pts < 2:
            # Degenerate: fall back to line
            return self._get_or_create_line_edge(p1, p2)

        # Chord-length parameterization for knots
        knots = [0.0]
        for i in range(1, n_pts):
            prev = interior_points_3d[i - 1]
            curr = interior_points_3d[i]
            d = math.sqrt(sum((a - b) ** 2 for a, b in zip(prev, curr)))
            knots.append(knots[-1] + d)
        # Normalize to [0, 1]
        total = knots[-1]
        if total > 1e-15:
            knots = [k / total for k in knots]
        else:
            knots = [i / (n_pts - 1) for i in range(n_pts)]

        knot_multiplicities = [2] + [1] * (n_pts - 2) + [2]

        bsp_id = self.b_spline_curve(1, cp_ids, knot_multiplicities, knots,
                                     ".POLYLINE_FORM.")
        ec_id = self.edge_curve(v1, v2, bsp_id, True)
        self._edge_cache[key] = (ec_id, v1, v2)
        return ec_id, True

    def _make_mixed_loop(self, tagged_edges_3d):
        """Make an EDGE_LOOP from a list of edge dicts with type info.

        Each element is a dict with:
            type: "line", "arc", or "bspline"
            start: (x,y,z)
            end: (x,y,z)
        For arcs, also:
            center: (x,y,z)
            axis: (x,y,z)
            ref_dir: (x,y,z)
            radius: float
        For bsplines, also:
            sample_points: list of (x,y,z) including start and end
        """
        oriented_edges = []
        for edge in tagged_edges_3d:
            p1 = edge['start']
            p2 = edge['end']
            direction = _sub(p2, p1)
            length = math.sqrt(_dot(direction, direction))
            if length < 1e-12:
                continue

            if edge['type'] == 'bspline':
                # Decompose degree-1 B-spline (polyline) into individual
                # LINE edges so they share with side face quad edges.
                pts = edge.get('sample_points', [p1, p2])
                for k in range(len(pts) - 1):
                    seg_p1 = pts[k]
                    seg_p2 = pts[k + 1]
                    seg_dir = _sub(seg_p2, seg_p1)
                    seg_len = math.sqrt(_dot(seg_dir, seg_dir))
                    if seg_len < 1e-12:
                        continue
                    seg_ec_id, seg_same_dir = self._get_or_create_line_edge(
                        seg_p1, seg_p2)
                    seg_oe_id = self.oriented_edge(seg_ec_id, seg_same_dir)
                    oriented_edges.append(seg_oe_id)
                continue
            elif edge['type'] == 'arc':
                ec_id, same_dir = self._get_or_create_arc_edge(
                    p1, p2, edge['center'], edge['axis'], edge['ref_dir'], edge['radius'],
                    ccw=edge.get('ccw', True)
                )
            else:
                ec_id, same_dir = self._get_or_create_line_edge(p1, p2)

            oe_id = self.oriented_edge(ec_id, same_dir)
            oriented_edges.append(oe_id)
        return self.edge_loop(oriented_edges)

    def add_planar_face_mixed(self, tagged_edges_3d, normal, hole_loop_ids=None):
        """
        Build an ADVANCED_FACE on a PLANE using a mixed line+arc outer boundary.

        Args:
            tagged_edges_3d: list of edge dicts (see _make_mixed_loop)
            normal: face normal (x,y,z)
            hole_loop_ids: optional list of pre-built edge_loop IDs for holes

        Returns:
            face entity ID
        """
        origin = tagged_edges_3d[0]['start']
        surface_id = self.plane(origin, normal)
        outer_loop_id = self._make_mixed_loop(tagged_edges_3d)
        outer_bound_id = self.face_outer_bound(outer_loop_id, True)

        bound_ids = [outer_bound_id]
        if hole_loop_ids:
            for loop_id in hole_loop_ids:
                hole_bound_id = self.face_bound(loop_id, False)
                bound_ids.append(hole_bound_id)

        return self.advanced_face(bound_ids, surface_id, True)

    # -----------------------------------------------------------------
    # High-level: cylindrical face from 4 corners
    # -----------------------------------------------------------------

    def add_cylindrical_face_mixed(self, cyl_origin, cyl_axis, cyl_ref, radius,
                                   tagged_edges_3d, face_same_sense=True):
        """Build an ADVANCED_FACE on a CYLINDRICAL_SURFACE using mixed edges.

        The boundary can contain line, arc, and bspline edges.

        Args:
            cyl_origin: cylinder axis origin
            cyl_axis: cylinder axis direction (unit)
            cyl_ref: reference direction for cylinder (radial at angle=0)
            radius: cylinder radius
            tagged_edges_3d: list of edge dicts (see _make_mixed_loop)
            face_same_sense: if True, face normal = surface outward normal

        Returns:
            face entity ID
        """
        surf_id = self.cylindrical_surface(cyl_origin, cyl_axis, cyl_ref, radius)
        loop_id = self._make_mixed_loop(tagged_edges_3d)
        bound_id = self.face_outer_bound(loop_id, True)
        return self.advanced_face([bound_id], surf_id, face_same_sense)

    # -----------------------------------------------------------------
    # High-level: build a bend (cylindrical) solid
    # -----------------------------------------------------------------

    def build_bend_solid(self, inner_corners, outer_corners, cyl_origin, cyl_axis,
                         cyl_ref, inner_radius, outer_radius, end_cap_pairs):
        """
        Build a curved solid for a bend zone with proper shared-edge topology.

        Returns:
            MANIFOLD_SOLID_BREP entity ID
        """
        face_ids = self._bend_faces(inner_corners, outer_corners, cyl_origin, cyl_axis,
                                    cyl_ref, inner_radius, outer_radius, end_cap_pairs)
        shell_id = self.closed_shell(face_ids)
        return self.manifold_solid_brep(shell_id)


    # -----------------------------------------------------------------
    # Body management
    # -----------------------------------------------------------------

    def add_body(self, brep_id, name="Body"):
        """Register a named solid (MANIFOLD_SOLID_BREP) for output."""
        self._bodies.append((brep_id, name))

    def add_sub_assembly(self, brep_ids, name, origin, z_axis, x_axis):
        """Register a sub-assembly (component model) with a placement transform.

        Args:
            brep_ids: list of MANIFOLD_SOLID_BREP entity IDs
            name: component reference name
            origin: (x, y, z) position
            z_axis: (dx, dy, dz) Z direction (normal)
            x_axis: (dx, dy, dz) X direction (reference)
        """
        # Create the placement axis
        axis_id = self.axis2_placement_3d(origin, z_axis, x_axis)
        self._sub_assemblies.append((brep_ids, name, axis_id))

    # -----------------------------------------------------------------
    # STEP file output
    # -----------------------------------------------------------------

    def write(self, filename):
        """Write complete STEP AP214 file.

        Bodies with the same name are grouped into a single PRODUCT with one
        SHAPE_REPRESENTATION containing all their MANIFOLD_SOLID_BREP entities.
        Sub-assemblies (component models) use REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION
        for positioning, allowing geometry reuse across identical components.
        """
        import re
        now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

        lines = []
        lines.append("ISO-10303-21;")
        lines.append("HEADER;")
        lines.append(f"FILE_DESCRIPTION(('FreeForm'),'2;1');")
        lines.append(f"FILE_NAME('{filename}','{now}',('FlexViz'),(''),'FlexViz STEP Writer','FlexViz','');")
        lines.append("FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));")
        lines.append("ENDSEC;")
        lines.append("DATA;")

        # Write all geometry entities
        for eid, text in self._entities:
            lines.append(f"#{eid}={text};")

        # Group bodies by name — bodies with identical names share one PRODUCT
        groups = {}  # name -> [brep_id, ...]
        for brep_id, body_name in self._bodies:
            groups.setdefault(body_name, []).append(brep_id)

        # Write product structure
        next_id = self._next_id

        app_ctx_id = next_id; next_id += 1
        app_proto = next_id; next_id += 1

        lines.append(f"#{app_ctx_id}=APPLICATION_CONTEXT("
                     f"'core data for automotive mechanical design processes');")
        lines.append(f"#{app_proto}=APPLICATION_PROTOCOL_DEFINITION('international standard',"
                     f"'automotive_design',2000,#{app_ctx_id});")

        # Context entities (shared)
        ctx_origin = next_id; next_id += 1
        ctx_dir_z = next_id; next_id += 1
        ctx_dir_x = next_id; next_id += 1
        ctx_axis = next_id; next_id += 1
        geom_ctx = next_id; next_id += 1
        length_unit = next_id; next_id += 1
        angle_unit = next_id; next_id += 1
        solid_angle = next_id; next_id += 1
        measure_len = next_id; next_id += 1
        measure_angle = next_id; next_id += 1
        measure_solid = next_id; next_id += 1
        uncert = next_id; next_id += 1

        lines.append(f"#{ctx_origin}=CARTESIAN_POINT('',(  0.,0.,0.));")
        lines.append(f"#{ctx_dir_z}=DIRECTION('',(  0.,0.,1.));")
        lines.append(f"#{ctx_dir_x}=DIRECTION('',(  1.,0.,0.));")
        lines.append(f"#{ctx_axis}=AXIS2_PLACEMENT_3D('',#{ctx_origin},#{ctx_dir_z},#{ctx_dir_x});")

        lines.append(f"#{geom_ctx}=("
                     f"GEOMETRIC_REPRESENTATION_CONTEXT(3)"
                     f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{uncert}))"
                     f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length_unit},#{angle_unit},#{solid_angle}))"
                     f"REPRESENTATION_CONTEXT('Context3D','3D Context'));")

        lines.append(f"#{length_unit}=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));")
        lines.append(f"#{angle_unit}=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));")
        lines.append(f"#{solid_angle}=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());")
        lines.append(f"#{measure_len}=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-03),#{length_unit});")
        lines.append(f"#{measure_angle}=PLANE_ANGLE_MEASURE_WITH_UNIT(PLANE_ANGLE_MEASURE(1.E-03),#{angle_unit});")
        lines.append(f"#{measure_solid}=SOLID_ANGLE_MEASURE_WITH_UNIT(SOLID_ANGLE_MEASURE(1.E-03),#{solid_angle});")
        lines.append(f"#{uncert}=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#{length_unit},"
                     f"'distance_accuracy_value','confusion accuracy');")

        # Decide structure: assembly mode (with sub-assemblies) vs simple mode
        has_sub_assemblies = len(self._sub_assemblies) > 0

        if has_sub_assemblies:
            # Assembly mode: top-level SHAPE_REPRESENTATION contains only axis
            # placements (no BREPs). All geometry (PCB, stiffeners, component
            # models) is in child reps linked via REPRESENTATION_RELATIONSHIP.

            # Create child SHAPE_REPRESENTATIONs for each unique component model
            sub_model_reps = {}  # tuple(brep_ids) -> child_shape_rep_id
            placement_entries = []

            for brep_ids, name, placement_axis_id in self._sub_assemblies:
                brep_key = tuple(brep_ids)
                if brep_key not in sub_model_reps:
                    child_rep = next_id; next_id += 1
                    child_brep_refs = ",".join(f"#{bid}" for bid in brep_ids)
                    lines.append(f"#{child_rep}=ADVANCED_BREP_SHAPE_REPRESENTATION('',"
                                 f"({child_brep_refs},#{ctx_axis}),#{geom_ctx});")
                    sub_model_reps[brep_key] = child_rep
                placement_entries.append(
                    (sub_model_reps[brep_key], placement_axis_id, name))

            # Create child reps for PCB bodies (identity transform)
            body_child_reps = []  # (child_rep_id, name)
            for group_name, brep_ids in groups.items():
                child_rep = next_id; next_id += 1
                brep_refs = ",".join(f"#{bid}" for bid in brep_ids)
                lines.append(f"#{child_rep}=ADVANCED_BREP_SHAPE_REPRESENTATION('{group_name}',"
                             f"({brep_refs},#{ctx_axis}),#{geom_ctx});")
                body_child_reps.append((child_rep, group_name))

            # Top-level assembly: only axis placements, no BREPs
            top_shape_rep = next_id; next_id += 1
            lines.append(f"#{top_shape_rep}=SHAPE_REPRESENTATION('FlexPCB',"
                         f"(#{ctx_axis}),#{geom_ctx});")

            # Top-level product
            top_prod = next_id; next_id += 1
            top_prod_ctx = next_id; next_id += 1
            top_pdf = next_id; next_id += 1
            top_pd = next_id; next_id += 1
            top_pds = next_id; next_id += 1
            top_sdr = next_id; next_id += 1

            lines.append(f"#{top_prod}=PRODUCT('FlexPCB','FlexPCB','',(#{top_prod_ctx}));")
            lines.append(f"#{top_prod_ctx}=PRODUCT_CONTEXT('',#{app_ctx_id},'mechanical');")
            lines.append(f"#{top_pdf}=PRODUCT_DEFINITION_FORMATION('','',#{top_prod});")
            lines.append(f"#{top_pd}=PRODUCT_DEFINITION('design','',#{top_pdf},#{app_ctx_id});")
            lines.append(f"#{top_pds}=PRODUCT_DEFINITION_SHAPE('','',#{top_pd});")
            lines.append(f"#{top_sdr}=SHAPE_DEFINITION_REPRESENTATION(#{top_pds},#{top_shape_rep});")

            # Link PCB bodies to top-level assembly (identity transform)
            for child_rep_id, body_name in body_child_reps:
                idt = next_id; next_id += 1
                rr = next_id; next_id += 1
                nauo = next_id; next_id += 1
                cdsr = next_id; next_id += 1
                pds2 = next_id; next_id += 1

                lines.append(f"#{idt}=ITEM_DEFINED_TRANSFORMATION('','',#{ctx_axis},#{ctx_axis});")
                lines.append(f"#{rr}=( REPRESENTATION_RELATIONSHIP('{body_name}','',#{child_rep_id},#{top_shape_rep})"
                             f" REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{idt})"
                             f" SHAPE_REPRESENTATION_RELATIONSHIP() );")
                lines.append(f"#{pds2}=PRODUCT_DEFINITION_SHAPE('Placement','Placement of {body_name}',#{nauo});")
                lines.append(f"#{nauo}=NEXT_ASSEMBLY_USAGE_OCCURRENCE('{body_name}','','{body_name}',#{top_pd},$,$);")
                lines.append(f"#{cdsr}=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{rr},#{pds2});")

            # Link component model instances to top-level assembly
            for child_rep_id, placement_axis_id, comp_name in placement_entries:
                idt = next_id; next_id += 1
                rr = next_id; next_id += 1
                nauo = next_id; next_id += 1
                cdsr = next_id; next_id += 1
                pds2 = next_id; next_id += 1

                lines.append(f"#{idt}=ITEM_DEFINED_TRANSFORMATION('','',#{ctx_axis},#{placement_axis_id});")
                lines.append(f"#{rr}=( REPRESENTATION_RELATIONSHIP('{comp_name}','',#{child_rep_id},#{top_shape_rep})"
                             f" REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{idt})"
                             f" SHAPE_REPRESENTATION_RELATIONSHIP() );")
                lines.append(f"#{pds2}=PRODUCT_DEFINITION_SHAPE('Placement','Placement of {comp_name}',#{nauo});")
                lines.append(f"#{nauo}=NEXT_ASSEMBLY_USAGE_OCCURRENCE('{comp_name}','','{comp_name}',#{top_pd},$,$);")
                lines.append(f"#{cdsr}=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{rr},#{pds2});")

        else:
            # Simple mode: one PRODUCT per unique body name (original behavior)
            for group_name, brep_ids in groups.items():
                brep_refs = ",".join(f"#{bid}" for bid in brep_ids)
                shape_rep = next_id; next_id += 1
                prod = next_id; next_id += 1
                prod_ctx = next_id; next_id += 1
                pdf = next_id; next_id += 1
                pd = next_id; next_id += 1
                pds = next_id; next_id += 1
                sdr = next_id; next_id += 1

                lines.append(f"#{shape_rep}=ADVANCED_BREP_SHAPE_REPRESENTATION('{group_name}',"
                             f"({brep_refs},#{ctx_axis}),#{geom_ctx});")
                lines.append(f"#{prod}=PRODUCT('{group_name}','{group_name}','',(#{prod_ctx}));")
                lines.append(f"#{prod_ctx}=PRODUCT_CONTEXT('',#{app_ctx_id},'mechanical');")
                lines.append(f"#{pdf}=PRODUCT_DEFINITION_FORMATION('','',#{prod});")
                lines.append(f"#{pd}=PRODUCT_DEFINITION('design','',#{pdf},#{app_ctx_id});")
                lines.append(f"#{pds}=PRODUCT_DEFINITION_SHAPE('','',#{pd});")
                lines.append(f"#{sdr}=SHAPE_DEFINITION_REPRESENTATION(#{pds},#{shape_rep});")


        lines.append("ENDSEC;")
        lines.append("END-ISO-10303-21;")

        with open(filename, 'w') as f:
            f.write("\n".join(lines))
            f.write("\n")
