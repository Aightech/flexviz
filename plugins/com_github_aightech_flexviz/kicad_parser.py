"""
KiCad .kicad_pcb file parser

Parses S-expression format used by KiCad into a tree structure
that can be queried for board data.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Union, Iterator, Optional
import gc
import math
import re

try:
    from .board_shapes import (
        read_layer_shapes, contour_vertices, contour_area, circle_contour,
        circle_points, has_arcs,
    )
except ImportError:
    from board_shapes import (
        read_layer_shapes, contour_vertices, contour_area, circle_contour,
        circle_points, has_arcs,
    )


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


_TOKENS = re.compile(r'"(?:[^"\\]|\\.)*"|[()]|[^\s()]+')


def parse_kicad_pcb(text: str) -> SExpr:
    """Parse a .kicad_pcb file content into S-expression tree.

    Gives the same tree as parse_sexpr, in one pass, because boards have
    hundreds of thousands of tokens.
    """
    # Looking for garbage while hundreds of thousands of nodes are made takes
    # a third of the time, and there is none
    collecting = gc.isenabled()
    gc.disable()
    try:
        return _parse_tokens(_TOKENS.findall(text))
    finally:
        if collecting:
            gc.enable()


def _parse_tokens(tokens: list) -> SExpr:
    top = SExpr("")
    parents, children = [], top.children
    name_follows = False
    for token in tokens:
        if token == "(":
            if name_follows:  # a list without a name
                name_follows = False
            node = SExpr("")
            children.append(node)
            parents.append(children)
            children = node.children
            name_follows = True
            continue
        if token == ")":
            if name_follows or not parents:
                raise ValueError("Unexpected closing parenthesis")
            children = parents.pop()
            if not parents:
                return top.children[0]
            continue
        if not parents:
            raise ValueError(f"Expected an opening parenthesis, got: {token}")
        if token[0] == '"' and token[-1] == '"' and len(token) > 1:
            token = token[1:-1]
            if "\\" in token:
                token = token.replace('\\"', '"').replace("\\\\", "\\")
        if name_follows:
            node.name = token
            name_follows = False
        else:
            children.append(token)
    raise ValueError("Unexpected end of input, missing closing paren")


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
    item_id: str = ""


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


def _item_id(item) -> str:
    """KiCad's id of an item. KiCad 7 and earlier call it tstamp."""
    found = item['uuid'] or item['tstamp']
    return found.get_string(0) if found else ""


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
        self._edge_cuts_cache = None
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

    def _edge_cuts(self) -> dict:
        """Board edges, split into the outline (largest shape) and the cutouts."""
        if self._edge_cuts_cache is None:
            shapes = read_layer_shapes(self.root, 'Edge.Cuts', include_footprints=True)
            contours = shapes.polygons + shapes.chained
            circles = [c for c in shapes.circles if c[2] > 0.01]

            outline = max(contours, key=contour_area, default=None)
            largest_circle = max(circles, key=lambda c: c[2], default=None)
            outline_area = contour_area(outline) if outline else 0.0
            if largest_circle and math.pi * largest_circle[2] ** 2 > outline_area:
                outline = circle_contour(*largest_circle)
                circles.remove(largest_circle)

            self._edge_cuts_cache = {
                'outline': outline or [],
                'cutouts': [c for c in contours if c is not outline],
                'circles': circles,
            }
        return self._edge_cuts_cache

    def get_board_outline(self) -> list[tuple[float, float]]:
        """Return the (x, y) vertices of the board outline, with arcs tessellated."""
        return contour_vertices(self._edge_cuts()['outline'])

    def get_board_outline_with_arcs(self) -> tuple[list[tuple[float, float]], list[dict]]:
        """
        Extract board outline with arc information preserved.

        Returns:
            Tuple of (vertices, segments): the tessellated outline, and the
            line/arc segments it came from (see ``board_shapes``).
        """
        outline = self._edge_cuts()['outline']
        return contour_vertices(outline), outline

    def get_cutout_contours(self) -> list[list[dict]]:
        """Openings that are not circles, as their lines and arcs (see ``board_shapes``)."""
        return self._edge_cuts()['cutouts']

    def get_circle_cutouts(self) -> list[CircleCutout]:
        """Return the circular openings in the board."""
        return [CircleCutout(center_x=x, center_y=y, radius=r)
                for x, y, r in self._edge_cuts()['circles']]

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
                    text=text,
                    item_id=_item_id(dim)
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

        Returns list of dicts: [{'text': str, 'x': float, 'y': float, 'id': str}, ...]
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
            results.append({'text': text, 'x': x, 'y': y, 'id': _item_id(text_elem)})

        # Also scan dimension text values on this layer
        for dim in self.get_dimensions(layer=layer):
            if dim.text:
                results.append({
                    'text': dim.text,
                    'x': (dim.start_x + dim.end_x) / 2,
                    'y': (dim.start_y + dim.end_y) / 2,
                    'id': dim.item_id,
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
        Extract the closed shapes of a layer (polygons, rectangles, circles,
        and loops of lines, arcs and curves).

        ``segments`` is filled when a shape has arcs or was drawn as separate
        segments, so STEP export can reproduce exact curves.
        """
        if layer not in self._layer_polygons_cache:
            shapes = read_layer_shapes(self.root, layer)
            polygons = [
                LayerPolygon(vertices=contour_vertices(c), layer=layer,
                             segments=c if has_arcs(c) else [])
                for c in shapes.polygons
            ]
            polygons += [LayerPolygon(vertices=circle_points(*c), layer=layer, segments=circle_contour(*c))
                         for c in shapes.circles if c[2] > 0]
            polygons += [LayerPolygon(vertices=contour_vertices(c), layer=layer, segments=c)
                         for c in shapes.chained]
            self._layer_polygons_cache[layer] = [p for p in polygons if len(p.vertices) >= 3]
        return self._layer_polygons_cache[layer]
