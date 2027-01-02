"""
Writes STEP files (AP214) in pure Python.

The low-level methods each write one STEP entity and return its number.
`step_board.py` builds solids with them, and `step_embed.py` copies component
models into the file. `write()` adds the product structure: one assembly with
the board, the stiffeners and every placed part.

With `mirror_y`, the file is the mirror image of the coordinates that are passed
in. KiCad's Y axis points down and that of CAD programs up, so a board that is
not mirrored would come out as its own mirror image.
"""

import os
from datetime import datetime

try:
    from .step_embed import StepEmbedder
    from .vectors import _cross, _dot, _normalize, _round_pt, _sub
except ImportError:
    from step_embed import StepEmbedder
    from vectors import _cross, _dot, _normalize, _round_pt, _sub


def step_string(text: str) -> str:
    """Text as a STEP string, with its quotes."""
    safe = "".join(c if " " <= c <= "~" else "".join(f"\\X2\\{unit}\\X0\\" for unit in _utf16(c)) for c in text
                   .replace("\\", "\\\\").replace("'", "''"))
    return f"'{safe}'"


def _utf16(character: str) -> list:
    data = character.encode("utf-16-be").hex().upper()
    return [data] if len(data) == 4 else [data[:4] + data[4:]]


def _real(value: float) -> str:
    """Number in the form that STEP asks for, which always has a point."""
    text = f"{value:.12g}"
    if "e" in text:
        digits, power = text.split("e")
        return f"{digits if '.' in digits else digits + '.'}E{int(power)}"
    return text if "." in text else text + "."


def _refs(numbers) -> str:
    return ",".join(f"#{n}" for n in numbers)


class StepWriter(StepEmbedder):
    """
    Collects solids and parts, and writes them to one STEP file.

        writer = StepWriter(mirror_y=True)
        add_slabs(writer, regions, contours, -0.2, 0.0, "FLEX_PCB")
        writer.write("board.step")
    """

    def __init__(self, mirror_y: bool = False):
        self._y = -1.0 if mirror_y else 1.0
        self._next_id = 1
        self._entities = []  # (number, text)

        # Entities that are written once: rounded value -> number
        self._point_cache = {}
        self._direction_cache = {}
        self._vertex_cache = {}
        self._edge_cache = {}

        self._bodies = []  # (solid, name)
        self._parts = []   # (root of an embedded file, name, placement)

        self._application = self._add("APPLICATION_CONTEXT('core data for automotive mechanical design processes')")
        self._add("APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,"
                  f"#{self._application})")
        self._context = self._make_context()
        self._identity = self._placement((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))

    def _add(self, text: str) -> int:
        number = self._next_id
        self._next_id += 1
        self._entities.append((number, text))
        return number

    def _make_context(self) -> int:
        length = self._add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
        angle = self._add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        solid_angle = self._add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
        accuracy = self._add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-6),#{length},"
                             "'distance_accuracy_value','confusion accuracy')")
        return self._add(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{accuracy}))"
                         f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length},#{angle},#{solid_angle}))"
                         "REPRESENTATION_CONTEXT('Context3D','3D Context'))")

    # -- points, directions and placements ---------------------------------------------

    def cartesian_point(self, coords) -> int:
        key = _round_pt(coords, 9)
        if key not in self._point_cache:
            x, y, z = key
            self._point_cache[key] = self._add(f"CARTESIAN_POINT('',({_real(x)},{_real(self._y * y)},{_real(z)}))")
        return self._point_cache[key]

    def direction(self, vector) -> int:
        return self._raw_direction((vector[0], self._y * vector[1], vector[2]))

    def _raw_direction(self, vector) -> int:
        """Direction in the coordinates of the file."""
        key = tuple(v + 0.0 for v in _round_pt(_normalize(vector), 12))
        if key not in self._direction_cache:
            self._direction_cache[key] = self._add(f"DIRECTION('',({','.join(map(_real, key))}))")
        return self._direction_cache[key]

    def axis2_placement_3d(self, origin, axis=(0.0, 0.0, 1.0), ref_dir=(1.0, 0.0, 0.0)) -> int:
        """Placement with its Z along `axis` and its X along `ref_dir`. Right-handed, also when mirrored."""
        return self._placement((origin[0], self._y * origin[1], origin[2]),
                               (axis[0], self._y * axis[1], axis[2]), (ref_dir[0], self._y * ref_dir[1], ref_dir[2]))

    def _placement(self, origin, axis, ref_dir) -> int:
        """Placement in the coordinates of the file."""
        point = self.cartesian_point((origin[0], self._y * origin[1], origin[2]))
        return self._add(f"AXIS2_PLACEMENT_3D('',#{point},#{self._raw_direction(axis)},#{self._raw_direction(ref_dir)})")

    def _round_placement(self, origin, axis, ref_dir) -> int:
        """Placement of something that turns around an axis.

        A mirror reverses the sense of turning, so the axis is reversed to keep it.
        """
        return self.axis2_placement_3d(origin, tuple(self._y * v for v in axis), ref_dir)

    # -- curves ------------------------------------------------------------------------

    def line(self, origin, direction) -> int:
        vector = self._add(f"VECTOR('',#{self.direction(direction)},1.)")
        return self._add(f"LINE('',#{self.cartesian_point(origin)},#{vector})")

    def circle(self, center, axis, ref_dir, radius) -> int:
        return self._add(f"CIRCLE('',#{self._round_placement(center, axis, ref_dir)},{_real(radius)})")

    def cubic_curve(self, control_points) -> int:
        """Smooth curve of cubic pieces. Each piece after the first adds two control points."""
        points = _refs(self.cartesian_point(p) for p in control_points)
        return self._add(f"B_SPLINE_CURVE_WITH_KNOTS('',3,({points}),.UNSPECIFIED.,.F.,.F.,"
                         f"{_cubic_knots(len(control_points))},.UNSPECIFIED.)")

    # -- surfaces ----------------------------------------------------------------------

    def plane(self, origin, normal) -> int:
        return self._add(f"PLANE('',#{self.axis2_placement_3d(origin, normal, _across(normal))})")

    def cylindrical_surface(self, origin, axis, ref_dir, radius) -> int:
        """Cylinder. Its normal points away from the axis."""
        return self._add(f"CYLINDRICAL_SURFACE('',#{self._round_placement(origin, axis, ref_dir)},{_real(radius)})")

    def b_spline_strip(self, low, high) -> int:
        """Surface between two cubic curves. Its normal is (along the curves) x (from low to high)."""
        rows = zip(low, high) if self._y > 0 else zip(high, low)
        points = ",".join(f"({_refs(self.cartesian_point(p) for p in row)})" for row in rows)
        multiplicities, knots = _cubic_knots(len(low)).split("),(")
        return self._add(f"B_SPLINE_SURFACE_WITH_KNOTS('',3,1,({points}),.UNSPECIFIED.,.F.,.F.,.F.,"
                         f"{multiplicities}),(2,2),({knots},(0.,1.),.UNSPECIFIED.)")

    # -- topology ----------------------------------------------------------------------

    def new_vertex(self, point) -> int:
        return self._add(f"VERTEX_POINT('',#{self.cartesian_point(point)})")

    def edge_curve(self, start, end, curve) -> int:
        """Edge between two vertices, in the direction of the curve."""
        return self._add(f"EDGE_CURVE('',#{start},#{end},#{curve},.T.)")

    def oriented_edge(self, edge, forward: bool = True) -> int:
        return self._add(f"ORIENTED_EDGE('',*,*,#{edge},{'.T.' if forward else '.F.'})")

    def edge_loop(self, oriented_edges) -> int:
        return self._add(f"EDGE_LOOP('',({_refs(oriented_edges)}))")

    def face_outer_bound(self, loop) -> int:
        """Outline of a face, counter-clockwise when seen from outside the solid."""
        return self._add(f"FACE_OUTER_BOUND('',#{loop},{'.T.' if self._y > 0 else '.F.'})")

    def face_bound(self, loop) -> int:
        """Hole of a face, clockwise when seen from outside the solid."""
        return self._add(f"FACE_BOUND('',#{loop},{'.T.' if self._y > 0 else '.F.'})")

    def advanced_face(self, bounds, surface, same_sense: bool = True) -> int:
        """Face. `same_sense` says that the normal of the surface points out of the solid."""
        return self._add(f"ADVANCED_FACE('',({_refs(bounds)}),#{surface},{'.T.' if same_sense else '.F.'})")

    def closed_shell(self, faces) -> int:
        return self._add(f"CLOSED_SHELL('',({_refs(faces)}))")

    def manifold_solid_brep(self, shell) -> int:
        return self._add(f"MANIFOLD_SOLID_BREP('',#{shell})")

    # -- triangle meshes ---------------------------------------------------------------

    def build_tessellated_solid(self, vertices, faces):
        """Solid with one flat face for each triangle, or None without triangles.

        Args:
            vertices: list of (x, y, z)
            faces: list of (i0, i1, i2), counter-clockwise when seen from outside
        """
        made = []
        for corners in ([vertices[i] for i in face] for face in faces):
            normal = _cross(_sub(corners[1], corners[0]), _sub(corners[2], corners[0]))
            if _dot(normal, normal) < 1e-24:
                continue
            edges = [self._straight_edge(p, q) for p, q in zip(corners, corners[1:] + corners[:1])]
            bound = self.face_outer_bound(self.edge_loop(edges))
            made.append(self.advanced_face([bound], self.plane(corners[0], normal)))
        return self.manifold_solid_brep(self.closed_shell(made)) if made else None

    def _straight_edge(self, p, q) -> int:
        """Line between two points, shared by the triangles on both sides."""
        ends = tuple(self._shared_vertex(point) for point in (p, q))
        if ends[::-1] in self._edge_cache:
            return self.oriented_edge(self._edge_cache[ends[::-1]], False)
        if ends not in self._edge_cache:
            self._edge_cache[ends] = self.edge_curve(*ends, self.line(p, _sub(q, p)))
        return self.oriented_edge(self._edge_cache[ends], True)

    def _shared_vertex(self, point) -> int:
        number = self.cartesian_point(point)
        if number not in self._vertex_cache:
            self._vertex_cache[number] = self._add(f"VERTEX_POINT('',#{number})")
        return self._vertex_cache[number]

    # -- products ----------------------------------------------------------------------

    def add_body(self, solid: int, name: str):
        """Add a solid. Solids with the same name become one product."""
        self._bodies.append((solid, name))

    def add_part(self, roots, name: str, origin, z_axis, x_axis):
        """Place a model that `embed_step_file` has copied into the file."""
        placement = self.axis2_placement_3d(origin, z_axis, x_axis)
        self._parts += [(root, name, placement) for root in roots]

    def write(self, filename: str):
        """Write the STEP file."""
        groups = {}
        for solid, name in self._bodies:
            groups.setdefault(name, []).append(solid)
        children = [(self._product(name, "ADVANCED_BREP_SHAPE_REPRESENTATION", [*solids, self._identity]),
                     name, self._identity) for name, solids in groups.items()]
        children += self._parts

        placements = dict.fromkeys([self._identity, *(placement for _, _, placement in children)])
        assembly, shape, _ = self._product("FlexPCB", "SHAPE_REPRESENTATION", placements)
        for (product, child_shape, child_axis), name, placement in children:
            self._place(assembly, shape, product, child_shape, child_axis, name, placement)

        name = step_string(os.path.basename(filename))
        now = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        with open(filename, "w", encoding="ascii", newline="\n") as file:
            file.write("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Folded flex PCB'),'2;1');\n"
                       f"FILE_NAME({name},'{now}',(''),(''),'FlexViz','FlexViz','');\n"
                       "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n")
            file.writelines(f"#{number}={text};\n" for number, text in self._entities)
            file.write("ENDSEC;\nEND-ISO-10303-21;\n")

    def _product(self, name: str, kind: str, items):
        """Product with a shape. Returns its definition, its shape and the placement that it is held by."""
        label = step_string(name)
        context = self._add(f"PRODUCT_CONTEXT('',#{self._application},'mechanical')")
        product = self._add(f"PRODUCT({label},{label},'',(#{context}))")
        self._add(f"PRODUCT_RELATED_PRODUCT_CATEGORY('part',$,(#{product}))")
        version = self._add(f"PRODUCT_DEFINITION_FORMATION('','',#{product})")
        stage = self._add(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{self._application},'design')")
        definition = self._add(f"PRODUCT_DEFINITION('design','',#{version},#{stage})")
        link = self._add(f"PRODUCT_DEFINITION_SHAPE('','',#{definition})")
        shape = self._add(f"{kind}({label},({_refs(items)}),#{self._context})")
        self._add(f"SHAPE_DEFINITION_REPRESENTATION(#{link},#{shape})")
        return definition, shape, self._identity

    def _place(self, assembly, assembly_shape, product, shape, axis, name, placement):
        """Put a product in the assembly, so that its `axis` lands on `placement`."""
        label = step_string(name)
        move = self._add(f"ITEM_DEFINED_TRANSFORMATION('','',#{axis},#{placement})")
        relation = self._add(f"(REPRESENTATION_RELATIONSHIP('','',#{shape},#{assembly_shape})"
                             f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{move})"
                             "SHAPE_REPRESENTATION_RELATIONSHIP())")
        use = self._add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE({label},{label},'',#{assembly},#{product},$)")
        link = self._add(f"PRODUCT_DEFINITION_SHAPE('Placement','',#{use})")
        self._add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{relation},#{link})")


def _cubic_knots(control_points: int) -> str:
    pieces = control_points // 2 - 1
    multiplicities = ",".join(["4"] + ["2"] * (pieces - 1) + ["4"])
    return f"({multiplicities}),({','.join(_real(i / pieces) for i in range(pieces + 1))})"


def _across(normal):
    """A direction at right angles to another one."""
    n = _normalize(normal)
    least = min(range(3), key=lambda i: abs(n[i]))
    return _normalize(tuple((i == least) - n[least] * n[i] for i in range(3)))
