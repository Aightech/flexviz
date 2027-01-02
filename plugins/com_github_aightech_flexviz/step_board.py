"""
Builds the folded board, and stiffeners, as exact STEP solids.

Flat regions are slabs and bends are pieces of a tube. Regions that touch share
their edges and have no wall between them, so the board is one solid. Straight
edges stay lines and arcs stay arcs. Only an edge that runs diagonally over a
bend, such as the rim of a hole, needs a free curve.
"""

import math

try:
    from .board_frame import Bend, region_shape
    from .exact_outline import Points, region_loops
    from .vectors import _add, _cross, _normalize, _scale, _sub
except ImportError:
    from board_frame import Bend, region_shape
    from exact_outline import Points, region_loops
    from vectors import _add, _cross, _normalize, _scale, _sub

# Largest distance (mm) between two folded regions that still touch
LARGEST_TEAR_MM = 1e-4

# An edge of a bend is straight or round if it is this exact (mm)
EXACT_MM = 1e-6

SMALLEST_RADIUS_MM = 1e-3

# A free curve has one piece for each of these angles (radians), on the board or around the bend
CURVE_STEP = math.pi / 12


def add_slabs(writer, regions, contours, low: float, high: float, name: str, shapes=None):
    """Add touching regions to the STEP file, as one solid if they stay connected.

    Args:
        contours: `Contour` of the board outline and of each hole, for the arcs
        low, high: Underside and upper side, measured from the top of the board
        shapes: `Frame` or `Bend` of each region, by default from its folds
    """
    shapes = shapes or [region_shape(region) for region in regions]
    for shape in shapes:
        if isinstance(shape, Bend) and min(shape.radius_at(low), shape.radius_at(high)) < SMALLEST_RADIUS_MM:
            raise ValueError(f"The bend of {math.degrees(shape.fold.angle):.6g} degrees over "
                             f"{shape.fold.zone_width:.3g} mm is too tight for a board of {high - low:.3g} mm")
    points = Points()
    loops = region_loops(regions, contours, points)
    builder = _SlabBuilder(writer, points, loops, shapes, low, high)
    for body in builder.bodies():
        writer.add_body(builder.solid(body), name)


class _SlabBuilder:
    def __init__(self, writer, points, loops, shapes, low, high):
        self.writer, self.points = writer, points
        self.loops, self.shapes = loops, shapes
        self.low, self.high = low, high
        self._vertices: dict = {}
        self._edges: dict = {}
        self._sides: dict = {}
        self._shared: set = set()

    def _key(self, edge):
        ends = frozenset(self.points.number(p) for p in (edge.start, edge.end))
        return ends, self.points.number(edge.mid) if edge.mid else None

    def bodies(self) -> list:
        """Lists of regions that hang together."""
        users: dict = {}
        for region, loops in enumerate(self.loops):
            for edge in (edge for loop in loops for edge in loop):
                users.setdefault(self._key(edge), []).append((region, edge))
        group = list(range(len(self.loops)))

        def find(region):
            while group[region] != region:
                region = group[region]
            return region

        torn = []
        for key, pair in users.items():
            if len(pair) == 2 and pair[0][0] != pair[1][0]:
                if self._touch(*pair):
                    self._shared.add(key)
                    group[find(pair[0][0])] = find(pair[1][0])
                else:
                    torn.append(pair)
            elif len(pair) > 2:
                torn.append(pair)
        if any(find(pair[0][0]) == find(pair[1][0]) for pair in torn):
            self._shared.clear()  # a ring that does not close: every region is a solid of its own
            return [[region] for region, loops in enumerate(self.loops) if loops]
        bodies: dict = {}
        for region, loops in enumerate(self.loops):
            if loops:
                bodies.setdefault(find(region), []).append(region)
        return list(bodies.values())

    def _touch(self, one, other) -> bool:
        return all(math.dist(self.shapes[one[0]].at(p, z), self.shapes[other[0]].at(p, z)) < LARGEST_TEAR_MM
                   for p in (one[1].start, one[1].end) for z in (self.low, self.high))

    def solid(self, body) -> int:
        self._vertices, self._edges, self._sides = {}, {}, {}
        faces = []
        for region in body:
            shape, loops = self.shapes[region], self.loops[region]
            faces += [self._cover(shape, loops, z) for z in (self.high, self.low)]
            faces += [self._wall(shape, edge) for loop in loops for edge in loop if self._key(edge) not in self._shared]
        return self.writer.manifold_solid_brep(self.writer.closed_shell(faces))

    # -- faces ---------------------------------------------------------------------

    def _cover(self, shape, loops, z) -> int:
        """Top or bottom face of a region."""
        w, top = self.writer, z == self.high
        bounds = []
        for i, loop in enumerate(loops):
            edges = [self._oriented(shape, edge, z, top) for edge in (loop if top else reversed(loop))]
            bounds.append((w.face_outer_bound if i == 0 else w.face_bound)(w.edge_loop(edges)))
        start = loops[0][0].start
        if isinstance(shape, Bend):
            surface = w.cylindrical_surface(shape.center, shape.axis, shape.normal(start), shape.radius_at(z))
            return w.advanced_face(bounds, surface, top == (shape.up < 0))
        normal = shape.direction((0.0, 0.0, 1.0 if top else -1.0))
        return w.advanced_face(bounds, w.plane(shape.at(start, z), normal), True)

    def _wall(self, shape, edge) -> int:
        """Face between the top and the bottom, along one edge."""
        w = self.writer
        loop = w.edge_loop([
            self._oriented(shape, edge, self.low, True), self._upright(shape, edge.end, True),
            self._oriented(shape, edge, self.high, False), self._upright(shape, edge.start, False)])
        bound = w.face_outer_bound(loop)
        kind = self._kind(shape, edge)
        if kind == "free":
            curves = [self._control_points(shape, edge, z) for z in (self.low, self.high)]
            return w.advanced_face([bound], w.b_spline_strip(*curves), True)
        start = shape.at(edge.start, self.low)
        if kind == "round" and not isinstance(shape, Bend):
            axis = shape.direction((0.0, 0.0, 1.0))
            center = shape.at(edge.center, self.low)
            return w.advanced_face([bound], w.cylindrical_surface(center, axis, _sub(start, center), edge.radius),
                                   edge.sweep > 0)
        if kind == "round":
            normal = _scale(self._turn_axis(shape, edge), shape.up)
        else:
            up = shape.normal(edge.start) if isinstance(shape, Bend) else shape.direction((0.0, 0.0, 1.0))
            normal = _cross(_sub(shape.at(edge.end, self.low), start), up)
        return w.advanced_face([bound], w.plane(start, _normalize(normal)), True)

    # -- edges -----------------------------------------------------------------------

    @staticmethod
    def _kind(shape, edge) -> str:
        """Form of an edge in 3D: line, round or free."""
        if not isinstance(shape, Bend):
            return "round" if edge.mid else "line"
        if edge.mid is None:
            (s1, along1), (s2, along2) = shape.local(edge.start), shape.local(edge.end)
            if abs(s1 - s2) < EXACT_MM:
                return "line"
            if abs(along1 - along2) < EXACT_MM:
                return "round"
        return "free"

    @staticmethod
    def _turn_axis(bend, edge):
        """Axis around which an edge across a bend turns counter-clockwise."""
        outward = _scale(bend.normal(edge.start), -bend.up)
        ahead = _sub(bend.at(edge.point(0.01)), bend.at(edge.start))
        axis = _cross(outward, ahead)
        sign = sum(a * b for a, b in zip(axis, bend.axis))
        return bend.axis if sign > 0 else _scale(bend.axis, -1.0)

    def _vertex(self, shape, point, z) -> int:
        key = (self.points.number(point), z)
        if key not in self._vertices:
            self._vertices[key] = self.writer.new_vertex(shape.at(point, z))
        return self._vertices[key]

    def _oriented(self, shape, edge, z, forward: bool) -> int:
        """The edge at one height, forwards or backwards. Regions that touch use the same one."""
        key, start = (*self._key(edge), z), self.points.number(edge.start)
        if key not in self._edges:
            ends = self._vertex(shape, edge.start, z), self._vertex(shape, edge.end, z)
            self._edges[key] = (self.writer.edge_curve(*ends, self._curve(shape, edge, z)), start)
        number, first = self._edges[key]
        return self.writer.oriented_edge(number, (first == start) == forward)

    def _upright(self, shape, point, up: bool) -> int:
        key = self.points.number(point)
        if key not in self._sides:
            low, high = shape.at(point, self.low), shape.at(point, self.high)
            line = self.writer.line(low, _sub(high, low))
            ends = self._vertex(shape, point, self.low), self._vertex(shape, point, self.high)
            self._sides[key] = self.writer.edge_curve(*ends, line)
        return self.writer.oriented_edge(self._sides[key], up)

    def _curve(self, shape, edge, z) -> int:
        w, kind = self.writer, self._kind(shape, edge)
        start = shape.at(edge.start, z)
        if kind == "line":
            return w.line(start, _sub(shape.at(edge.end, z), start))
        if kind == "free":
            return w.cubic_curve(self._control_points(shape, edge, z))
        if isinstance(shape, Bend):
            center, axis, radius = shape.axis_point(edge.start), self._turn_axis(shape, edge), shape.radius_at(z)
        else:
            center, radius = shape.at(edge.center, z), edge.radius
            axis = shape.direction((0.0, 0.0, 1.0 if edge.sweep > 0 else -1.0))
        return w.circle(center, axis, _sub(start, center), radius)

    @staticmethod
    def _control_points(bend, edge, z) -> list:
        """Control points of a cubic curve that follows an edge over a bend."""
        turned = abs(bend.local(edge.start)[0] - bend.local(edge.end)[0]) / bend.radius
        if edge.mid:
            turned = max(abs(edge.sweep), 2 * edge.radius / bend.radius)
        pieces = max(2, math.ceil(turned / CURVE_STEP))
        step, tiny = 1.0 / pieces, 1e-4

        def third(t):
            """A third of the way that the curve goes in one piece, at its speed at t."""
            change = _sub(bend.at(edge.point(t + tiny), z), bend.at(edge.point(t - tiny), z))
            return _scale(change, step / 3 / (2 * tiny))

        control = []
        for i in range(pieces + 1):
            position, ahead = bend.at(edge.point(i * step), z), third(i * step)
            if i:
                control.append(_sub(position, ahead))
            if i in (0, pieces):
                control.append(position)
            if i < pieces:
                control.append(_add(position, ahead))
        return control
