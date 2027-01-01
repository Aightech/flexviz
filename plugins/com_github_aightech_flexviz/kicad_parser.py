"""
KiCad .kicad_pcb file parser

Parses S-expression format used by KiCad into a tree structure
that can be queried for board data.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Union, Iterator, Optional
import re

# Default sagitta target (mm) for adaptive arc tessellation in rendering paths.
# Sagitta is the max deflection between an arc and its chord-approximation;
# 0.05 mm is below typical screen resolution at PCB scale, so corners look
# smooth without bloating vertex counts.
RENDER_ARC_SAGITTA_MM = 0.05


@dataclass
class SExpr:
    """
    Represents an S-expression node.

    Can be either:
    - A list node with a name and children: (name child1 child2 ...)
    - An atom (string, number, or symbol)
    """
    name: str
    children: list = field(default_factory=list)

    def __getitem__(self, key: Union[int, str]) -> Union['SExpr', str, None]:
        """
        Access children by index or find child by name.

        expr[0] -> first child
        expr['layer'] -> first child named 'layer'
        """
        if isinstance(key, int):
            if key < len(self.children):
                return self.children[key]
            return None
        else:
            for child in self.children:
                if isinstance(child, SExpr) and child.name == key:
                    return child
            return None

    def find_all(self, name: str) -> Iterator['SExpr']:
        """Find all direct children with the given name."""
        for child in self.children:
            if isinstance(child, SExpr) and child.name == name:
                yield child

    def get_value(self, index: int = 0) -> Union[str, float, None]:
        """Get atom value at index (after the name)."""
        if index < len(self.children):
            val = self.children[index]
            if isinstance(val, str):
                return val
            elif isinstance(val, SExpr):
                return val.name
        return None

    def get_float(self, index: int = 0) -> float:
        """Get float value at index."""
        val = self.get_value(index)
        if val is not None:
            try:
                return float(val)
            except (ValueError, TypeError):
                pass
        return 0.0

    def get_string(self, index: int = 0) -> str:
        """Get string value at index."""
        val = self.get_value(index)
        return str(val) if val is not None else ""

    def __repr__(self):
        if not self.children:
            return f"SExpr({self.name!r})"
        return f"SExpr({self.name!r}, {self.children!r})"


class SExprTokenizer:
    """Tokenize S-expression input."""

    TOKEN_PATTERN = re.compile(
        r'''
        (?P<LPAREN>\()|
        (?P<RPAREN>\))|
        (?P<STRING>"(?:[^"\\]|\\.)*")|
        (?P<ATOM>[^\s()]+)
        ''',
        re.VERBOSE
    )

    def __init__(self, text: str):
        self.text = text
        self.pos = 0
        self.tokens = list(self._tokenize())
        self.token_pos = 0

    def _tokenize(self) -> Iterator[tuple[str, str]]:
        """Generate tokens from input text."""
        for match in self.TOKEN_PATTERN.finditer(self.text):
            kind = match.lastgroup
            value = match.group()
            if kind == 'STRING':
                # Remove quotes and unescape
                value = value[1:-1].replace('\\"', '"').replace('\\\\', '\\')
            yield (kind, value)

    def peek(self) -> Optional[tuple[str, str]]:
        """Look at next token without consuming."""
        if self.token_pos < len(self.tokens):
            return self.tokens[self.token_pos]
        return None

    def next(self) -> Optional[tuple[str, str]]:
        """Consume and return next token."""
        token = self.peek()
        if token:
            self.token_pos += 1
        return token

    def expect(self, kind: str) -> str:
        """Consume token of expected kind, raise if not found."""
        token = self.next()
        if token is None:
            raise ValueError(f"Unexpected end of input, expected {kind}")
        if token[0] != kind:
            raise ValueError(f"Expected {kind}, got {token[0]}: {token[1]}")
        return token[1]


def parse_sexpr(tokenizer: SExprTokenizer) -> SExpr:
    """Parse an S-expression from tokenizer."""
    tokenizer.expect('LPAREN')

    # First element is the name
    token = tokenizer.next()
    if token is None:
        raise ValueError("Unexpected end of input in S-expression")

    if token[0] == 'LPAREN':
        # Nested expression as first element - unusual but handle it
        tokenizer.token_pos -= 1
        name = ""
    else:
        name = token[1]

    children = []

    while True:
        token = tokenizer.peek()
        if token is None:
            raise ValueError("Unexpected end of input, missing closing paren")

        if token[0] == 'RPAREN':
            tokenizer.next()
            break
        elif token[0] == 'LPAREN':
            children.append(parse_sexpr(tokenizer))
        else:
            tokenizer.next()
            children.append(token[1])

    return SExpr(name, children)


def parse_kicad_pcb(text: str) -> SExpr:
    """Parse a .kicad_pcb file content into S-expression tree."""
    tokenizer = SExprTokenizer(text)
    return parse_sexpr(tokenizer)


def load_kicad_pcb(filepath: Union[str, Path]) -> SExpr:
    """Load and parse a .kicad_pcb file."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    text = filepath.read_text(encoding='utf-8')
    return parse_kicad_pcb(text)


@dataclass
class BoardInfo:
    """Basic board information extracted from kicad_pcb."""
    thickness: float = 1.6  # mm
    layers: list = field(default_factory=list)
    title: str = ""
    date: str = ""


@dataclass
class LayerPolygon:
    """A closed polygon from a user/graphic layer."""
    vertices: list  # list of (x, y) tuples
    layer: str
    segments: list = field(default_factory=list)  # OutlineSegment-compatible dicts (optional)


@dataclass
class GraphicLine:
    """A graphic line element."""
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    layer: str
    width: float = 0.1
    stroke_type: str = "solid"  # solid, dash, dot, etc.


@dataclass
class Dimension:
    """A dimension annotation."""
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    layer: str
    value: float  # The dimension value
    text: str  # The displayed text (may include units, degree symbol)


@dataclass
class CircleCutout:
    """A circular cutout/hole on Edge.Cuts layer."""
    center_x: float
    center_y: float
    radius: float


@dataclass
class TraceSegment:
    """A copper trace segment."""
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    width: float
    layer: str
    net: int = 0


@dataclass
class Pad:
    """A component pad."""
    number: str
    pad_type: str  # thru_hole, smd, np_thru_hole
    shape: str  # circle, rect, oval, roundrect, custom
    at_x: float
    at_y: float
    at_angle: float = 0
    size_x: float = 0
    size_y: float = 0
    drill: float = 0
    layers: list = field(default_factory=list)


@dataclass
class Model3D:
    """A 3D model reference for a component."""
    path: str
    offset: tuple[float, float, float] = (0, 0, 0)
    scale: tuple[float, float, float] = (1, 1, 1)
    rotate: tuple[float, float, float] = (0, 0, 0)
    hide: bool = False


@dataclass
class DrillHole:
    """A drill hole (through-hole pad or mounting hole)."""
    center_x: float
    center_y: float
    diameter: float
    plated: bool = True  # True for thru_hole pads, False for np_thru_hole


@dataclass
class Footprint:
    """A component footprint."""
    library: str
    name: str
    at_x: float
    at_y: float
    at_angle: float = 0
    layer: str = "F.Cu"
    reference: str = ""
    value: str = ""
    pads: list = field(default_factory=list)
    model_path: str = ""
    models: list = field(default_factory=list)  # List of Model3D


class KiCadPCB:
    """
    Parsed KiCad PCB with extracted data.

    Usage:
        pcb = KiCadPCB.load("board.kicad_pcb")
        outline = pcb.get_board_outline()
        traces = pcb.get_traces()
    """

    def __init__(self, root: SExpr):
        self.root = root
        self._board_info = None
        self._outline = None
        self._polygon_cutouts = None  # Polygon cutouts from Edge.Cuts
        self._circle_cutouts = None   # Circle cutouts from Edge.Cuts
        self._graphic_lines = None
        self._dimensions = None
        self._traces = None
        self._footprints = None
        self._layer_polygons_cache = {}  # Cache for layer polygon extraction

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'KiCadPCB':
        """Load a .kicad_pcb file."""
        root = load_kicad_pcb(filepath)
        return cls(root)

    @classmethod
    def parse(cls, text: str) -> 'KiCadPCB':
        """Parse .kicad_pcb content from string."""
        root = parse_kicad_pcb(text)
        return cls(root)

    def get_board_info(self) -> BoardInfo:
        """Extract basic board information."""
        if self._board_info is not None:
            return self._board_info

        info = BoardInfo()

        # Get general section
        general = self.root['general']
        if general:
            thickness = general['thickness']
            if thickness:
                info.thickness = thickness.get_float(0)

        # Get layers
        layers_section = self.root['layers']
        if layers_section:
            for child in layers_section.children:
                if isinstance(child, SExpr):
                    layer_name = child.get_string(0)
                    if layer_name:
                        info.layers.append(layer_name)

        # Get title block info
        title_block = self.root['title_block']
        if title_block:
            title = title_block['title']
            if title:
                info.title = title.get_string(0)
            date = title_block['date']
            if date:
                info.date = date.get_string(0)

        self._board_info = info
        return info

    def get_board_outline(self) -> list[tuple[float, float]]:
        """
        Extract board outline from Edge.Cuts layer.

        Returns list of (x, y) vertices forming the outline polygon (largest polygon).
        """
        self._parse_edge_cuts_polygons()
        return self._outline

    def get_polygon_cutouts(self) -> list[list[tuple[float, float]]]:
        """
        Get polygon cutouts from Edge.Cuts layer.

        Returns list of polygon vertex lists representing internal cutouts
        (all closed polygons except the largest/outer one).
        """
        self._parse_edge_cuts_polygons()
        return self._polygon_cutouts

    def get_board_outline_with_arcs(self) -> tuple[list[tuple[float, float]], list[dict]]:
        """
        Extract board outline with arc information preserved.

        Returns:
            Tuple of (vertices, segments) where:
            - vertices: list of (x, y) points (for compatibility, arcs linearized)
            - segments: list of segment dicts with keys:
                - type: "line" or "arc"
                - start: (x, y)
                - end: (x, y)
                - mid: (x, y) for arcs (point on arc)
                - center: (x, y) for arcs
                - radius: float for arcs
        """
        import math

        # Collect raw segments with type info
        raw_segments = []  # [(start, end, type, arc_info), ...]

        for line in self.root.find_all('gr_line'):
            layer = line['layer']
            if layer and layer.get_string(0) == 'Edge.Cuts':
                start = line['start']
                end = line['end']
                if start and end:
                    raw_segments.append({
                        'type': 'line',
                        'start': (start.get_float(0), start.get_float(1)),
                        'end': (end.get_float(0), end.get_float(1)),
                    })

        for arc in self.root.find_all('gr_arc'):
            layer = arc['layer']
            if layer and layer.get_string(0) == 'Edge.Cuts':
                start = arc['start']
                mid = arc['mid']
                end = arc['end']
                if start and end:
                    start_pt = (start.get_float(0), start.get_float(1))
                    end_pt = (end.get_float(0), end.get_float(1))
                    mid_pt = (mid.get_float(0), mid.get_float(1)) if mid else None

                    # Calculate arc center and radius from 3 points
                    center = None
                    radius = 0.0
                    if mid_pt:
                        ax, ay = start_pt
                        bx, by = mid_pt
                        cx, cy = end_pt

                        d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
                        if abs(d) > 1e-10:
                            ux = ((ax*ax + ay*ay) * (by - cy) + (bx*bx + by*by) * (cy - ay) + (cx*cx + cy*cy) * (ay - by)) / d
                            uy = ((ax*ax + ay*ay) * (cx - bx) + (bx*bx + by*by) * (ax - cx) + (cx*cx + cy*cy) * (bx - ax)) / d
                            center = (ux, uy)
                            radius = math.sqrt((ax - ux)**2 + (ay - uy)**2)

                    raw_segments.append({
                        'type': 'arc',
                        'start': start_pt,
                        'end': end_pt,
                        'mid': mid_pt,
                        'center': center,
                        'radius': radius,
                    })

        for rect in self.root.find_all('gr_rect'):
            layer = rect['layer']
            if layer and layer.get_string(0) == 'Edge.Cuts':
                start = rect['start']
                end = rect['end']
                if start and end:
                    x1, y1 = start.get_float(0), start.get_float(1)
                    x2, y2 = end.get_float(0), end.get_float(1)
                    raw_segments.append({'type': 'line', 'start': (x1, y1), 'end': (x2, y1)})
                    raw_segments.append({'type': 'line', 'start': (x2, y1), 'end': (x2, y2)})
                    raw_segments.append({'type': 'line', 'start': (x2, y2), 'end': (x1, y2)})
                    raw_segments.append({'type': 'line', 'start': (x1, y2), 'end': (x1, y1)})

        if not raw_segments:
            return [], []

        # Order segments into a closed polygon
        ordered_segments = self._order_segments_with_arcs(raw_segments)

        if not ordered_segments:
            return [], []

        # Find the largest polygon (outline) by computing approximate area
        def polygon_area_from_segments(segs):
            # Extract vertices for area calculation
            verts = [s['start'] for s in segs]
            n = len(verts)
            if n < 3:
                return 0
            area = 0
            for i in range(n):
                j = (i + 1) % n
                area += verts[i][0] * verts[j][1]
                area -= verts[j][0] * verts[i][1]
            return abs(area) / 2

        # Sort by area, largest first
        ordered_segments.sort(key=polygon_area_from_segments, reverse=True)

        # Use the largest as outline
        outline_segments = ordered_segments[0] if ordered_segments else []

        # Generate vertices from segments (linearize arcs for rendering).
        # Use adaptive sagitta tessellation so rounded corners look smooth at
        # every radius without bloating the vertex list.
        vertices = []
        for seg in outline_segments:
            vertices.append(seg['start'])
            if seg['type'] == 'arc' and seg.get('mid'):
                arc_verts = self._arc_to_vertices(seg, max_sagitta=RENDER_ARC_SAGITTA_MM)
                vertices.extend(arc_verts[1:-1])  # Skip start (already added) and end (added by next segment)

        return vertices, outline_segments

    def _order_segments_with_arcs(self, segments: list, tolerance: float = 0.01) -> list[list[dict]]:
        """
        Order segments (including arcs) into continuous closed polygons.
        Returns list of all closed polygons, each as a list of segment dicts.
        """
        if not segments:
            return []

        def point_eq(p1, p2):
            return abs(p1[0] - p2[0]) < tolerance and abs(p1[1] - p2[1]) < tolerance

        remaining = list(segments)
        all_polygons = []

        while remaining:
            # Start a new polygon with the first remaining segment
            current_seg = remaining.pop(0)
            ordered = [current_seg]

            max_iterations = len(segments) * 2
            iterations = 0

            while remaining and iterations < max_iterations:
                iterations += 1
                found = False
                current_end = ordered[-1]['end']
                current_start = ordered[0]['start']

                for i, seg in enumerate(remaining):
                    # Check if segment connects to end
                    if point_eq(seg['start'], current_end):
                        ordered.append(seg)
                        remaining.pop(i)
                        found = True
                        break
                    elif point_eq(seg['end'], current_end):
                        # Reverse segment
                        seg['start'], seg['end'] = seg['end'], seg['start']
                        ordered.append(seg)
                        remaining.pop(i)
                        found = True
                        break
                    # Check if segment connects to start
                    elif point_eq(seg['end'], current_start):
                        ordered.insert(0, seg)
                        remaining.pop(i)
                        found = True
                        break
                    elif point_eq(seg['start'], current_start):
                        # Reverse segment
                        seg['start'], seg['end'] = seg['end'], seg['start']
                        ordered.insert(0, seg)
                        remaining.pop(i)
                        found = True
                        break

                if not found:
                    break

            # Store this polygon if closed and has enough segments
            if len(ordered) >= 3:
                # Check if closed
                if point_eq(ordered[0]['start'], ordered[-1]['end']):
                    all_polygons.append(ordered)

        return all_polygons

    def _arc_to_vertices(self, arc_seg: dict, segments_per_90deg: int = 8,
                         max_seg_length: float = 0.0,
                         max_sagitta: float = 0.0) -> list[tuple[float, float]]:
        """Convert an arc segment to linearized vertices.

        max_sagitta (mm), when > 0, drives adaptive tessellation: the number
        of segments is chosen so each chord deflects from the true arc by at
        most max_sagitta. Tight corners get more samples, gentle curves get
        fewer. Takes precedence over max_seg_length and segments_per_90deg.
        """
        import math

        start = arc_seg['start']
        mid = arc_seg.get('mid')
        end = arc_seg['end']

        if not mid:
            return [start, end]

        # Use the existing linearize_arc logic
        arc_segments = self._linearize_arc(start, mid, end, segments_per_90deg,
                                           max_seg_length=max_seg_length,
                                           max_sagitta=max_sagitta)

        # Extract vertices from segments
        vertices = [start]
        for seg in arc_segments:
            vertices.append(seg[1])

        return vertices

    def _linearize_arc(
        self,
        start: tuple[float, float],
        mid: tuple[float, float],
        end: tuple[float, float],
        segments_per_90deg: int = 8,
        max_seg_length: float = 0.0,
        max_sagitta: float = 0.0
    ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """
        Linearize an arc defined by 3 points into line segments.

        Args:
            start: Start point of arc
            mid: Middle point of arc (on the arc)
            end: End point of arc
            segments_per_90deg: Number of segments per 90 degrees of arc
                (used only when max_seg_length and max_sagitta are both 0)
            max_seg_length: If > 0 and max_sagitta is 0, use chord-length
                based tessellation.
            max_sagitta: If > 0, use adaptive sagitta-based tessellation —
                each chord deflects from the true arc by at most this many
                mm. Takes precedence over the other tessellation modes.

        Returns:
            List of line segments [(p1, p2), ...]
        """
        import math

        if mid is None:
            # No mid point, just return straight line
            return [(start, end)]

        # Calculate circle center from 3 points
        # Using the perpendicular bisector method
        ax, ay = start
        bx, by = mid
        cx, cy = end

        d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-10:
            # Points are collinear, return straight line
            return [(start, end)]

        ux = ((ax*ax + ay*ay) * (by - cy) + (bx*bx + by*by) * (cy - ay) + (cx*cx + cy*cy) * (ay - by)) / d
        uy = ((ax*ax + ay*ay) * (cx - bx) + (bx*bx + by*by) * (ax - cx) + (cx*cx + cy*cy) * (bx - ax)) / d

        center = (ux, uy)
        radius = math.sqrt((ax - ux)**2 + (ay - uy)**2)

        # Calculate angles
        angle_start = math.atan2(ay - uy, ax - ux)
        angle_mid = math.atan2(by - uy, bx - ux)
        angle_end = math.atan2(cy - uy, cx - ux)

        # Determine arc direction (clockwise or counter-clockwise)
        # by checking if mid is on the shorter or longer arc
        def normalize_angle(a):
            while a < 0:
                a += 2 * math.pi
            while a >= 2 * math.pi:
                a -= 2 * math.pi
            return a

        angle_start = normalize_angle(angle_start)
        angle_mid = normalize_angle(angle_mid)
        angle_end = normalize_angle(angle_end)

        # Check if going CCW from start through mid to end
        def angle_between(a1, a2):
            diff = a2 - a1
            while diff < 0:
                diff += 2 * math.pi
            while diff >= 2 * math.pi:
                diff -= 2 * math.pi
            return diff

        ccw_to_mid = angle_between(angle_start, angle_mid)
        ccw_to_end = angle_between(angle_start, angle_end)

        if ccw_to_mid < ccw_to_end:
            # CCW direction
            total_angle = ccw_to_end
            direction = 1
        else:
            # CW direction
            total_angle = 2 * math.pi - ccw_to_end
            direction = -1

        # Calculate number of segments
        if max_sagitta > 0 and radius > 0:
            # Adaptive: pick subdivision so each chord deflects from the arc
            # by at most max_sagitta mm. sagitta s = r(1 - cos(θ/2)), so the
            # angle per chord is θ = 2·acos(1 - s/r). Tight curves get more
            # samples, gentle curves get fewer.
            if max_sagitta >= radius:
                num_segments = 2  # one chord per half-arc is enough
            else:
                theta_per_seg = 2.0 * math.acos(1.0 - max_sagitta / radius)
                num_segments = max(2, int(math.ceil(total_angle / theta_per_seg)))
        elif max_seg_length > 0:
            arc_length = radius * total_angle
            num_segments = max(2, int(math.ceil(arc_length / max_seg_length)))
        else:
            num_segments = max(2, int(total_angle / (math.pi / 2) * segments_per_90deg))

        # Generate points along arc
        segments = []
        prev_point = start

        for i in range(1, num_segments + 1):
            t = i / num_segments
            angle = angle_start + direction * total_angle * t
            x = ux + radius * math.cos(angle)
            y = uy + radius * math.sin(angle)
            point = (x, y)
            segments.append((prev_point, point))
            prev_point = point

        return segments

    def _order_segments(self, segments: list, tolerance: float = 0.01) -> list[list[tuple[float, float]]]:
        """
        Order line segments into continuous polygons.
        Returns list of all closed polygons found.
        """
        if not segments:
            return []

        def point_eq(p1, p2):
            return abs(p1[0] - p2[0]) < tolerance and abs(p1[1] - p2[1]) < tolerance

        remaining = list(segments)
        all_polygons = []

        while remaining:
            # Start a new polygon with the first remaining segment
            ordered = [remaining[0][0], remaining[0][1]]
            remaining.pop(0)

            # Keep adding segments that connect
            max_iterations = len(segments) * 2
            iterations = 0

            while remaining and iterations < max_iterations:
                iterations += 1
                found = False

                for i, seg in enumerate(remaining):
                    # Check if segment connects to end of ordered list
                    if point_eq(seg[0], ordered[-1]):
                        ordered.append(seg[1])
                        remaining.pop(i)
                        found = True
                        break
                    elif point_eq(seg[1], ordered[-1]):
                        ordered.append(seg[0])
                        remaining.pop(i)
                        found = True
                        break
                    # Check if segment connects to start of ordered list
                    elif point_eq(seg[1], ordered[0]):
                        ordered.insert(0, seg[0])
                        remaining.pop(i)
                        found = True
                        break
                    elif point_eq(seg[0], ordered[0]):
                        ordered.insert(0, seg[1])
                        remaining.pop(i)
                        found = True
                        break

                if not found:
                    # No connecting segment found, polygon is complete
                    break

            # Remove duplicate end point if polygon is closed
            if len(ordered) > 1 and point_eq(ordered[0], ordered[-1]):
                ordered.pop()

            # Store this polygon if it has at least 3 vertices
            if len(ordered) >= 3:
                all_polygons.append(ordered)

        return all_polygons

    def _parse_edge_cuts_polygons(self):
        """Parse all polygons from Edge.Cuts layer."""
        if self._outline is not None:
            return  # Already parsed

        # Collect all Edge.Cuts segments
        segments = []

        for line in self.root.find_all('gr_line'):
            layer = line['layer']
            if layer and layer.get_string(0) == 'Edge.Cuts':
                start = line['start']
                end = line['end']
                if start and end:
                    segments.append((
                        (start.get_float(0), start.get_float(1)),
                        (end.get_float(0), end.get_float(1))
                    ))

        for arc in self.root.find_all('gr_arc'):
            layer = arc['layer']
            if layer and layer.get_string(0) == 'Edge.Cuts':
                start = arc['start']
                mid = arc['mid']
                end = arc['end']
                if start and end:
                    arc_segments = self._linearize_arc(
                        (start.get_float(0), start.get_float(1)),
                        (mid.get_float(0), mid.get_float(1)) if mid else None,
                        (end.get_float(0), end.get_float(1)),
                        max_seg_length=2.0
                    )
                    segments.extend(arc_segments)

        for rect in self.root.find_all('gr_rect'):
            layer = rect['layer']
            if layer and layer.get_string(0) == 'Edge.Cuts':
                start = rect['start']
                end = rect['end']
                if start and end:
                    x1, y1 = start.get_float(0), start.get_float(1)
                    x2, y2 = end.get_float(0), end.get_float(1)
                    segments.append(((x1, y1), (x2, y1)))
                    segments.append(((x2, y1), (x2, y2)))
                    segments.append(((x2, y2), (x1, y2)))
                    segments.append(((x1, y2), (x1, y1)))

        # Order segments into polygons
        all_polygons = self._order_segments(segments)

        if not all_polygons:
            self._outline = []
            self._polygon_cutouts = []
            return

        # Calculate area for each polygon
        def polygon_area(vertices):
            n = len(vertices)
            if n < 3:
                return 0
            area = 0
            for i in range(n):
                j = (i + 1) % n
                area += vertices[i][0] * vertices[j][1]
                area -= vertices[j][0] * vertices[i][1]
            return abs(area) / 2

        # Sort by area (largest first)
        all_polygons.sort(key=polygon_area, reverse=True)

        # Largest is the outline, rest are cutouts
        self._outline = all_polygons[0]
        self._polygon_cutouts = all_polygons[1:] if len(all_polygons) > 1 else []

    def get_circle_cutouts(self) -> list[CircleCutout]:
        """
        Get circular cutouts from Edge.Cuts layer.

        Returns list of CircleCutout objects representing holes in the board.
        """
        if self._circle_cutouts is not None:
            return self._circle_cutouts

        import math

        self._circle_cutouts = []

        for circle in self.root.find_all('gr_circle'):
            layer = circle['layer']
            if layer and layer.get_string(0) == 'Edge.Cuts':
                center = circle['center']
                end = circle['end']

                if center and end:
                    cx = center.get_float(0)
                    cy = center.get_float(1)
                    ex = end.get_float(0)
                    ey = end.get_float(1)

                    # Calculate radius from center to end point
                    radius = math.sqrt((ex - cx)**2 + (ey - cy)**2)

                    if radius > 0.01:  # Ignore very small circles
                        self._circle_cutouts.append(CircleCutout(
                            center_x=cx,
                            center_y=cy,
                            radius=radius
                        ))

        return self._circle_cutouts

    def get_graphic_lines(self, layer: str = None) -> list[GraphicLine]:
        """
        Get graphic lines, optionally filtered by layer.

        Args:
            layer: Filter by layer name (e.g., 'User.1'), or None for all
        """
        if self._graphic_lines is None:
            self._graphic_lines = []

            for line in self.root.find_all('gr_line'):
                layer_expr = line['layer']
                if not layer_expr:
                    continue

                line_layer = layer_expr.get_string(0)
                start = line['start']
                end = line['end']

                if not start or not end:
                    continue

                stroke = line['stroke']
                width = 0.1
                stroke_type = "solid"

                if stroke:
                    width_expr = stroke['width']
                    if width_expr:
                        width = width_expr.get_float(0)
                    type_expr = stroke['type']
                    if type_expr:
                        stroke_type = type_expr.get_string(0)
                else:
                    # Legacy format
                    width_expr = line['width']
                    if width_expr:
                        width = width_expr.get_float(0)

                self._graphic_lines.append(GraphicLine(
                    start_x=start.get_float(0),
                    start_y=start.get_float(1),
                    end_x=end.get_float(0),
                    end_y=end.get_float(1),
                    layer=line_layer,
                    width=width,
                    stroke_type=stroke_type
                ))

        if layer is None:
            return self._graphic_lines

        return [l for l in self._graphic_lines if l.layer == layer]

    def get_dimensions(self, layer: str = None) -> list[Dimension]:
        """
        Get dimension annotations, optionally filtered by layer.

        Args:
            layer: Filter by layer name (e.g., 'User.1'), or None for all
        """
        if self._dimensions is None:
            self._dimensions = []

            for dim in self.root.find_all('dimension'):
                layer_expr = dim['layer']
                if not layer_expr:
                    continue

                dim_layer = layer_expr.get_string(0)

                # Get dimension type (KiCad 7+)
                dim_type = dim['type']

                # Get points - format varies by KiCad version and dimension type
                pts = dim['pts']
                start_x, start_y = 0, 0
                end_x, end_y = 0, 0

                if pts:
                    xy_list = list(pts.find_all('xy'))
                    if len(xy_list) >= 2:
                        start_x = xy_list[0].get_float(0)
                        start_y = xy_list[0].get_float(1)
                        end_x = xy_list[1].get_float(0)
                        end_y = xy_list[1].get_float(1)

                # Get the text/value
                gr_text = dim['gr_text']
                text = ""
                value = 0.0

                if gr_text:
                    text = gr_text.get_string(0)
                    # Try to parse numeric value from text
                    # Handle formats like "90", "90°", "+90°", "-45.5°"
                    match = re.search(r'([+-]?\d+\.?\d*)', text)
                    if match:
                        try:
                            value = float(match.group(1))
                        except ValueError:
                            pass

                self._dimensions.append(Dimension(
                    start_x=start_x,
                    start_y=start_y,
                    end_x=end_x,
                    end_y=end_y,
                    layer=dim_layer,
                    value=value,
                    text=text
                ))

        if layer is None:
            return self._dimensions

        return [d for d in self._dimensions if d.layer == layer]

    def get_traces(self, layer: str = None) -> list[TraceSegment]:
        """
        Get copper trace segments, optionally filtered by layer.

        Args:
            layer: Filter by layer name (e.g., 'F.Cu'), or None for all
        """
        if self._traces is None:
            self._traces = []

            for segment in self.root.find_all('segment'):
                layer_expr = segment['layer']
                if not layer_expr:
                    continue

                seg_layer = layer_expr.get_string(0)
                start = segment['start']
                end = segment['end']
                width = segment['width']
                net = segment['net']

                if not start or not end:
                    continue

                self._traces.append(TraceSegment(
                    start_x=start.get_float(0),
                    start_y=start.get_float(1),
                    end_x=end.get_float(0),
                    end_y=end.get_float(1),
                    width=width.get_float(0) if width else 0.25,
                    layer=seg_layer,
                    net=int(net.get_float(0)) if net else 0
                ))

        if layer is None:
            return self._traces

        return [t for t in self._traces if t.layer == layer]

    def get_footprints(self) -> list[Footprint]:
        """Get all footprints (components) on the board."""
        if self._footprints is not None:
            return self._footprints

        self._footprints = []

        for fp in self.root.find_all('footprint'):
            lib_name = fp.get_string(0)
            parts = lib_name.split(':')
            library = parts[0] if len(parts) > 1 else ""
            name = parts[-1]

            at = fp['at']
            at_x, at_y, at_angle = 0, 0, 0
            if at:
                at_x = at.get_float(0)
                at_y = at.get_float(1)
                at_angle = at.get_float(2)

            layer_expr = fp['layer']
            layer = layer_expr.get_string(0) if layer_expr else "F.Cu"

            # Get reference and value
            reference = ""
            value = ""
            for prop in fp.find_all('property'):
                prop_name = prop.get_string(0)
                if prop_name == "Reference":
                    reference = prop.get_string(1)
                elif prop_name == "Value":
                    value = prop.get_string(1)

            # Legacy format for reference/value
            if not reference:
                ref_expr = fp['fp_text']
                # Would need to iterate to find 'reference' type

            # Get 3D models
            model_path = ""
            models = []
            for model in fp.find_all('model'):
                m_path = model.get_string(0)
                if not model_path:
                    model_path = m_path  # Keep first for backwards compat

                # Parse offset, scale, rotate
                m_offset = (0.0, 0.0, 0.0)
                m_scale = (1.0, 1.0, 1.0)
                m_rotate = (0.0, 0.0, 0.0)
                m_hide = False

                offset_expr = model['offset']
                if offset_expr:
                    xyz = offset_expr['xyz']
                    if xyz:
                        m_offset = (xyz.get_float(0), xyz.get_float(1), xyz.get_float(2))

                scale_expr = model['scale']
                if scale_expr:
                    xyz = scale_expr['xyz']
                    if xyz:
                        m_scale = (xyz.get_float(0), xyz.get_float(1), xyz.get_float(2))

                rotate_expr = model['rotate']
                if rotate_expr:
                    xyz = rotate_expr['xyz']
                    if xyz:
                        m_rotate = (xyz.get_float(0), xyz.get_float(1), xyz.get_float(2))

                hide_expr = model['hide']
                if hide_expr and hide_expr.get_string(0) == 'yes':
                    m_hide = True

                models.append(Model3D(
                    path=m_path,
                    offset=m_offset,
                    scale=m_scale,
                    rotate=m_rotate,
                    hide=m_hide
                ))

            # Get pads
            pads = []
            for pad_expr in fp.find_all('pad'):
                pad_num = pad_expr.get_string(0)
                pad_type = pad_expr.get_string(1)
                pad_shape = pad_expr.get_string(2)

                pad_at = pad_expr['at']
                pad_x, pad_y, pad_angle = 0, 0, 0
                if pad_at:
                    pad_x = pad_at.get_float(0)
                    pad_y = pad_at.get_float(1)
                    pad_angle = pad_at.get_float(2)

                pad_size = pad_expr['size']
                size_x, size_y = 0, 0
                if pad_size:
                    size_x = pad_size.get_float(0)
                    size_y = pad_size.get_float(1)

                drill_expr = pad_expr['drill']
                drill = 0
                if drill_expr:
                    # Handle oval drills: (drill oval X Y) vs round: (drill D)
                    first = drill_expr.get_string(0) if drill_expr.children else ""
                    if first == "oval":
                        # Oval drill: use max dimension for cutout circle
                        drill = max(drill_expr.get_float(1), drill_expr.get_float(2))
                    else:
                        drill = drill_expr.get_float(0)

                pad_layers = []
                layers_expr = pad_expr['layers']
                if layers_expr:
                    pad_layers = [l for l in layers_expr.children if isinstance(l, str)]

                pads.append(Pad(
                    number=pad_num,
                    pad_type=pad_type,
                    shape=pad_shape,
                    at_x=pad_x,
                    at_y=pad_y,
                    at_angle=pad_angle,
                    size_x=size_x,
                    size_y=size_y,
                    drill=drill,
                    layers=pad_layers
                ))

            self._footprints.append(Footprint(
                library=library,
                name=name,
                at_x=at_x,
                at_y=at_y,
                at_angle=at_angle,
                layer=layer,
                reference=reference,
                value=value,
                pads=pads,
                model_path=model_path,
                models=models
            ))

        return self._footprints

    def get_drill_holes(self) -> list[DrillHole]:
        """
        Get all drill holes from through-hole pads and mounting holes.

        Returns absolute positions (footprint position + pad offset with rotation).
        """
        import math

        holes = []
        footprints = self.get_footprints()

        for fp in footprints:
            # KiCad Y-down coords: negate angle for standard math rotation
            fp_angle_rad = math.radians(-fp.at_angle)
            cos_a = math.cos(fp_angle_rad)
            sin_a = math.sin(fp_angle_rad)

            for pad in fp.pads:
                if pad.drill > 0:
                    # Rotate pad offset by footprint angle
                    rotated_x = pad.at_x * cos_a - pad.at_y * sin_a
                    rotated_y = pad.at_x * sin_a + pad.at_y * cos_a

                    # Add to footprint position
                    abs_x = fp.at_x + rotated_x
                    abs_y = fp.at_y + rotated_y

                    # Determine if plated
                    plated = pad.pad_type != 'np_thru_hole'

                    holes.append(DrillHole(
                        center_x=abs_x,
                        center_y=abs_y,
                        diameter=pad.drill,
                        plated=plated
                    ))

        return holes

    def get_available_layers(self) -> list[str]:
        """
        Get list of all layer names defined in the PCB.

        Returns:
            List of layer names (e.g., ['F.Cu', 'B.Cu', 'User.1', 'User.2', ...])
        """
        info = self.get_board_info()
        return info.layers

    def get_layer_texts(self, layer: str) -> list[dict]:
        """
        Get all gr_text items on a specific layer.

        Returns list of dicts: [{'text': str, 'x': float, 'y': float}, ...]
        """
        results = []
        for text_elem in self.root.find_all('gr_text'):
            layer_expr = text_elem['layer']
            if not layer_expr or layer_expr.get_string(0) != layer:
                continue
            text = text_elem.get_string(0)
            at = text_elem['at']
            x = at.get_float(0) if at else 0.0
            y = at.get_float(1) if at else 0.0
            results.append({'text': text, 'x': x, 'y': y})

        # Also scan dimension text values on this layer
        for dim in self.get_dimensions(layer=layer):
            if dim.text:
                results.append({
                    'text': dim.text,
                    'x': (dim.start_x + dim.end_x) / 2,
                    'y': (dim.start_y + dim.end_y) / 2,
                })
        return results

    def get_user_layers(self) -> list[str]:
        """
        Get list of User layers (User.1, User.2, etc.).

        These are commonly used for stiffener outlines and other annotations.
        """
        return [l for l in self.get_available_layers() if l.startswith("User.")]

    def get_layer_polygons(self, layer: str) -> list[LayerPolygon]:
        """
        Extract closed polygons from a specific layer.

        Supports:
        - gr_poly: Explicit polygons
        - gr_rect: Rectangles (converted to 4-vertex polygon)
        - gr_line/gr_arc: Connected line/arc segments forming closed shapes

        Args:
            layer: Layer name (e.g., 'User.2')

        Returns:
            List of LayerPolygon objects
        """
        import math
        if layer in self._layer_polygons_cache:
            return self._layer_polygons_cache[layer]

        polygons = []

        # 1. Extract explicit polygons (gr_poly)
        #    KiCad 10+ can store arcs inside pts as (arc (start ..) (mid ..) (end ..))
        for poly in self.root.find_all('gr_poly'):
            layer_expr = poly['layer']
            if not layer_expr or layer_expr.get_string(0) != layer:
                continue

            pts = poly['pts']
            if pts:
                vertices = []
                segments = []
                # Plain xy points
                for xy in pts.find_all('xy'):
                    vertices.append((xy.get_float(0), xy.get_float(1)))
                # Arc sub-elements (KiCad 10+). Tessellate to adaptive sagitta
                # so the polygon's vertex list reflects the actual curvature
                # (rendering uses .vertices, while STEP export uses .segments).
                for arc in pts.find_all('arc'):
                    a_start = arc['start']
                    a_mid = arc['mid']
                    a_end = arc['end']
                    if a_start and a_end:
                        sp = (a_start.get_float(0), a_start.get_float(1))
                        ep = (a_end.get_float(0), a_end.get_float(1))
                        mp = (a_mid.get_float(0), a_mid.get_float(1)) if a_mid else None
                        vertices.append(sp)
                        center = None
                        radius = 0.0
                        if mp:
                            ax, ay = sp
                            bx, by = mp
                            cx, cy = ep
                            d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
                            if abs(d) > 1e-10:
                                ux = ((ax*ax + ay*ay) * (by - cy) + (bx*bx + by*by) * (cy - ay) + (cx*cx + cy*cy) * (ay - by)) / d
                                uy = ((ax*ax + ay*ay) * (cx - bx) + (bx*bx + by*by) * (ax - cx) + (cx*cx + cy*cy) * (bx - ax)) / d
                                center = (ux, uy)
                                radius = math.sqrt((ax - ux)**2 + (ay - uy)**2)
                            # Add intermediate samples along the arc so the
                            # rendered polygon shows the curve.
                            arc_verts = self._arc_to_vertices(
                                {'start': sp, 'mid': mp, 'end': ep},
                                max_sagitta=RENDER_ARC_SAGITTA_MM,
                            )
                            vertices.extend(arc_verts[1:-1])
                        segments.append({
                            'type': 'arc', 'start': sp, 'end': ep,
                            'mid': mp, 'center': center, 'radius': radius,
                        })
                if len(vertices) >= 3:
                    polygons.append(LayerPolygon(
                        vertices=vertices, layer=layer,
                        segments=segments if segments else []))

        # 2. Extract rectangles (gr_rect) and convert to polygons
        #    Rounded rectangles (with radius) are deferred to step 4
        #    so their arc metadata is preserved.
        for rect in self.root.find_all('gr_rect'):
            layer_expr = rect['layer']
            if not layer_expr or layer_expr.get_string(0) != layer:
                continue

            radius_expr = rect['radius']
            if radius_expr and radius_expr.get_float(0) > 0:
                continue  # handled in step 4 with arc segments

            start = rect['start']
            end = rect['end']
            if start and end:
                x1, y1 = start.get_float(0), start.get_float(1)
                x2, y2 = end.get_float(0), end.get_float(1)
                vertices = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                polygons.append(LayerPolygon(vertices=vertices, layer=layer))

        # 3. Extract circles (gr_circle) and convert to polygon approximations
        import math
        for circle in self.root.find_all('gr_circle'):
            layer_expr = circle['layer']
            if not layer_expr or layer_expr.get_string(0) != layer:
                continue

            center = circle['center']
            end = circle['end']
            if center and end:
                cx = center.get_float(0)
                cy = center.get_float(1)
                ex = end.get_float(0)
                ey = end.get_float(1)
                radius = math.sqrt((ex - cx) ** 2 + (ey - cy) ** 2)

                if radius > 0:
                    # Adaptive sagitta: N segments such that each chord
                    # deflects from the circle by at most RENDER_ARC_SAGITTA_MM.
                    # θ = 2·acos(1 - s/r) per segment over a full 2π.
                    if RENDER_ARC_SAGITTA_MM < radius:
                        theta = 2.0 * math.acos(1.0 - RENDER_ARC_SAGITTA_MM / radius)
                        num_segments = max(8, int(math.ceil(2.0 * math.pi / theta)))
                    else:
                        num_segments = 8
                    vertices = []
                    for i in range(num_segments):
                        angle = 2 * math.pi * i / num_segments
                        x = cx + radius * math.cos(angle)
                        y = cy + radius * math.sin(angle)
                        vertices.append((x, y))
                    polygons.append(LayerPolygon(vertices=vertices, layer=layer))

        # 4. Extract connected line/arc segments and form closed polygons
        #    Preserve arc metadata (center, radius, mid) for exact STEP export.
        raw_segments = []  # list of dicts with type/start/end/mid/center/radius

        for line in self.root.find_all('gr_line'):
            layer_expr = line['layer']
            if not layer_expr or layer_expr.get_string(0) != layer:
                continue

            start = line['start']
            end = line['end']
            if start and end:
                raw_segments.append({
                    'type': 'line',
                    'start': (start.get_float(0), start.get_float(1)),
                    'end': (end.get_float(0), end.get_float(1)),
                })

        for arc in self.root.find_all('gr_arc'):
            layer_expr = arc['layer']
            if not layer_expr or layer_expr.get_string(0) != layer:
                continue

            start = arc['start']
            mid = arc['mid']
            end = arc['end']
            if start and end:
                start_pt = (start.get_float(0), start.get_float(1))
                end_pt = (end.get_float(0), end.get_float(1))
                mid_pt = (mid.get_float(0), mid.get_float(1)) if mid else None

                center = None
                radius = 0.0
                if mid_pt:
                    ax, ay = start_pt
                    bx, by = mid_pt
                    cx, cy = end_pt
                    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
                    if abs(d) > 1e-10:
                        ux = ((ax*ax + ay*ay) * (by - cy) + (bx*bx + by*by) * (cy - ay) + (cx*cx + cy*cy) * (ay - by)) / d
                        uy = ((ax*ax + ay*ay) * (cx - bx) + (bx*bx + by*by) * (ax - cx) + (cx*cx + cy*cy) * (bx - ax)) / d
                        center = (ux, uy)
                        radius = math.sqrt((ax - ux)**2 + (ay - uy)**2)

                raw_segments.append({
                    'type': 'arc',
                    'start': start_pt,
                    'end': end_pt,
                    'mid': mid_pt,
                    'center': center,
                    'radius': radius,
                })

        # Only handle rounded gr_rect here (sharp ones already handled in step 2)
        for rect in self.root.find_all('gr_rect'):
            layer_expr = rect['layer']
            if not layer_expr or layer_expr.get_string(0) != layer:
                continue

            radius_expr = rect['radius']
            r = radius_expr.get_float(0) if radius_expr else 0.0
            if r <= 0:
                continue  # sharp rects already handled in step 2

            start = rect['start']
            end = rect['end']
            if not (start and end):
                continue

            x1, y1 = start.get_float(0), start.get_float(1)
            x2, y2 = end.get_float(0), end.get_float(1)
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1

            # Rounded rectangle: 4 lines + 4 quarter-circle arcs
            r = min(r, (x2 - x1) / 2, (y2 - y1) / 2)

            # Bottom edge
            raw_segments.append({'type': 'line',
                'start': (x1 + r, y1), 'end': (x2 - r, y1)})
            # BR corner arc (center at x2-r, y1+r)
            raw_segments.append({'type': 'arc',
                'start': (x2 - r, y1), 'end': (x2, y1 + r),
                'mid': (x2 - r + r * math.cos(-math.pi/4),
                        y1 + r + r * math.sin(-math.pi/4)),
                'center': (x2 - r, y1 + r), 'radius': r})
            # Right edge
            raw_segments.append({'type': 'line',
                'start': (x2, y1 + r), 'end': (x2, y2 - r)})
            # TR corner arc
            raw_segments.append({'type': 'arc',
                'start': (x2, y2 - r), 'end': (x2 - r, y2),
                'mid': (x2 - r + r * math.cos(math.pi/4),
                        y2 - r + r * math.sin(math.pi/4)),
                'center': (x2 - r, y2 - r), 'radius': r})
            # Top edge
            raw_segments.append({'type': 'line',
                'start': (x2 - r, y2), 'end': (x1 + r, y2)})
            # TL corner arc
            raw_segments.append({'type': 'arc',
                'start': (x1 + r, y2), 'end': (x1, y2 - r),
                'mid': (x1 + r + r * math.cos(3 * math.pi/4),
                        y2 - r + r * math.sin(3 * math.pi/4)),
                'center': (x1 + r, y2 - r), 'radius': r})
            # Left edge
            raw_segments.append({'type': 'line',
                'start': (x1, y2 - r), 'end': (x1, y1 + r)})
            # BL corner arc
            raw_segments.append({'type': 'arc',
                'start': (x1, y1 + r), 'end': (x1 + r, y1),
                'mid': (x1 + r + r * math.cos(5 * math.pi/4),
                        y1 + r + r * math.sin(5 * math.pi/4)),
                'center': (x1 + r, y1 + r), 'radius': r})

        if raw_segments:
            if hasattr(self, '_order_segments_with_arcs'):
                ordered = self._order_segments_with_arcs(raw_segments)
                for seg_list in ordered:
                    # Build a vertex list that includes intermediate samples
                    # along each arc, so rendering shows the curvature. The
                    # structural seg_list (with arc center/radius/mid) is kept
                    # on the polygon for STEP export.
                    verts = []
                    for s in seg_list:
                        verts.append(s['start'])
                        if s['type'] == 'arc' and s.get('mid'):
                            arc_verts = self._arc_to_vertices(
                                s, max_sagitta=RENDER_ARC_SAGITTA_MM
                            )
                            verts.extend(arc_verts[1:-1])
                    if len(verts) >= 3:
                        polygons.append(LayerPolygon(
                            vertices=verts, layer=layer, segments=seg_list))
            else:
                # Fallback: linearize arcs and use plain ordering
                lin_segs = []
                for s in raw_segments:
                    if s['type'] == 'arc' and s.get('mid'):
                        lin_segs.extend(self._linearize_arc(
                            s['start'], s['mid'], s['end'],
                            max_sagitta=RENDER_ARC_SAGITTA_MM))
                    else:
                        lin_segs.append((s['start'], s['end']))
                for vertices in self._order_segments(lin_segs):
                    if len(vertices) >= 3:
                        polygons.append(LayerPolygon(
                            vertices=vertices, layer=layer))

        self._layer_polygons_cache[layer] = polygons
        return polygons

    def get_layer_polygon_vertices(self, layer: str) -> list[list[tuple[float, float]]]:
        """
        Get polygon vertices from a layer as simple lists.

        Convenience method that returns just the vertex lists without LayerPolygon wrapper.

        Args:
            layer: Layer name (e.g., 'User.2')

        Returns:
            List of vertex lists, each representing a closed polygon
        """
        return [poly.vertices for poly in self.get_layer_polygons(layer)]
