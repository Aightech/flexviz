"""
Closed shapes drawn on a board layer.

KiCad can describe the same outline as loose lines and arcs, a rectangle
(optionally with rounded corners), a polygon, a circle, a Bezier curve, or as
graphics inside a footprint. This module turns all of them into *contours*:
ordered lists of segment dicts forming a closed loop.

A segment dict has ``type`` ("line" or "arc"), ``start`` and ``end``; arcs also
have ``mid``, ``center`` and ``radius``. Coordinates are millimetres, Y down.

Nodes are the ``SExpr`` objects produced by ``kicad_parser``.
"""

import math
from dataclasses import dataclass, field

try:
    from .polygon_ops import signed_area
except ImportError:
    from polygon_ops import signed_area

Point = tuple[float, float]

# Sagitta target (mm) for arc tessellation: the largest distance allowed
# between an arc and the chords that approximate it. 0.05 mm is below screen
# resolution at PCB scale, so corners look smooth without bloating the mesh.
RENDER_ARC_SAGITTA_MM = 0.05

# Endpoints closer than this (mm) are considered connected.
JOIN_TOLERANCE_MM = 0.01


@dataclass
class LayerShapes:
    """Closed shapes found on one layer."""
    polygons: list[list[dict]] = field(default_factory=list)  # gr_poly and gr_rect
    chained: list[list[dict]] = field(default_factory=list)   # loops of lines, arcs, curves
    circles: list[tuple[float, float, float]] = field(default_factory=list)  # (cx, cy, radius)


# ---------------------------------------------------------------------------
# Segments and arcs
# ---------------------------------------------------------------------------

def line_segment(start: Point, end: Point) -> dict:
    return {'type': 'line', 'start': start, 'end': end}


def circle_from_points(a: Point, b: Point, c: Point):
    """Return ``(center, radius)`` through three points, or ``(None, 0.0)`` if collinear."""
    (ax, ay), (bx, by), (cx, cy) = a, b, c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-10:
        return None, 0.0
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return (ux, uy), math.hypot(ax - ux, ay - uy)


def arc_segment(start: Point, mid: Point, end: Point) -> dict:
    """Arc from *start* to *end* passing through *mid* (``None`` if unknown)."""
    center, radius = circle_from_points(start, mid, end) if mid else (None, 0.0)
    return {'type': 'arc', 'start': start, 'end': end, 'mid': mid,
            'center': center, 'radius': radius}


def arc_points(segment: dict, max_sagitta: float = RENDER_ARC_SAGITTA_MM) -> list[Point]:
    """Points along an arc, both ends included, within *max_sagitta* of the true curve."""
    start, end, center = segment['start'], segment['end'], segment.get('center')
    if not center:
        return [start, end]

    cx, cy = center
    radius = segment['radius']
    a_start = math.atan2(start[1] - cy, start[0] - cx)
    to_mid = (math.atan2(segment['mid'][1] - cy, segment['mid'][0] - cx) - a_start) % (2 * math.pi)
    to_end = (math.atan2(end[1] - cy, end[0] - cx) - a_start) % (2 * math.pi)
    sweep = to_end if to_mid < to_end else to_end - 2 * math.pi

    count = max(2, math.ceil(abs(sweep) / _chord_angle(radius, max_sagitta)))
    inner = [(cx + radius * math.cos(a_start + sweep * i / count),
              cy + radius * math.sin(a_start + sweep * i / count))
             for i in range(1, count)]
    return [start, *inner, end]


def circle_points(cx: float, cy: float, radius: float,
                  max_sagitta: float = RENDER_ARC_SAGITTA_MM) -> list[Point]:
    """Vertices of a polygon approximating a circle within *max_sagitta*."""
    count = max(8, math.ceil(2 * math.pi / _chord_angle(radius, max_sagitta)))
    return [(cx + radius * math.cos(2 * math.pi * i / count),
             cy + radius * math.sin(2 * math.pi * i / count)) for i in range(count)]


def _chord_angle(radius: float, max_sagitta: float) -> float:
    """Largest angle one chord may span: sagitta = r * (1 - cos(angle / 2))."""
    if max_sagitta >= radius:
        return math.pi
    return 2 * math.acos(1 - max_sagitta / radius)


def circle_contour(cx: float, cy: float, radius: float) -> list[dict]:
    """A circle as four quarter arcs."""
    def at(eighth):
        angle = eighth * math.pi / 4
        return (cx + radius * math.cos(angle), cy + radius * math.sin(angle))
    return [arc_segment(at(i), at(i + 1), at((i + 2) % 8)) for i in range(0, 8, 2)]


def contour_vertices(contour: list[dict]) -> list[Point]:
    """Polygon vertices of a contour, with arcs tessellated."""
    vertices = []
    for seg in contour:
        points = arc_points(seg) if seg['type'] == 'arc' else [seg['start'], seg['end']]
        vertices.extend(points[:-1])  # the next segment adds the shared end point
    return vertices


def contour_area(contour: list[dict]) -> float:
    return abs(signed_area(contour_vertices(contour)))


def has_arcs(contour: list[dict]) -> bool:
    return any(seg['type'] == 'arc' for seg in contour)


# ---------------------------------------------------------------------------
# Reading KiCad graphics
# ---------------------------------------------------------------------------

def read_layer_shapes(root, layer: str, include_footprints: bool = False) -> LayerShapes:
    """Collect every closed shape on *layer*.

    Args:
        root: ``SExpr`` of the whole board
        layer: KiCad layer name, e.g. "Edge.Cuts"
        include_footprints: also read graphics that belong to footprints
    """
    shapes = LayerShapes()
    loose = []
    _read_graphics(root, 'gr_', layer, lambda p: p, shapes, loose)
    if include_footprints:
        for footprint in root.find_all('footprint'):
            _read_graphics(footprint, 'fp_', layer, _footprint_transform(footprint), shapes, loose)
    shapes.chained = chain_segments(loose)
    return shapes


def _footprint_transform(footprint):
    """Map footprint-local coordinates to board coordinates."""
    at = footprint['at']
    if not at:
        return lambda p: p
    x, y = at.get_float(0), at.get_float(1)
    # Y points down in KiCad: negate the angle for the standard rotation formula
    angle = math.radians(-at.get_float(2))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    return lambda p: (p[0] * cos_a - p[1] * sin_a + x, p[0] * sin_a + p[1] * cos_a + y)


def _read_graphics(parent, prefix, layer, transform, shapes, loose):
    """Append the graphics of one parent node to *shapes* and *loose*."""
    def on_layer(kind):
        for node in parent.find_all(prefix + kind):
            node_layer = node['layer']
            if node_layer and node_layer.get_string(0) == layer:
                yield node

    def point(node):
        return transform((node.get_float(0), node.get_float(1))) if node else None

    for node in on_layer('poly'):
        contour = _polygon_contour(node, point)
        if len(contour) >= 2:
            shapes.polygons.append(contour)

    for node in on_layer('rect'):
        if node['start'] and node['end']:
            radius = node['radius'].get_float(0) if node['radius'] else 0.0
            local = _rectangle_contour(
                (node['start'].get_float(0), node['start'].get_float(1)),
                (node['end'].get_float(0), node['end'].get_float(1)), radius)
            shapes.polygons.append([_transform_segment(s, transform) for s in local])

    for node in on_layer('circle'):
        center, edge = point(node['center']), point(node['end'])
        if center and edge:
            shapes.circles.append((*center, math.dist(center, edge)))

    for node in on_layer('line'):
        start, end = point(node['start']), point(node['end'])
        if start and end:
            loose.append(line_segment(start, end))

    for node in on_layer('arc'):
        start, end = point(node['start']), point(node['end'])
        if start and end:
            loose.append(arc_segment(start, point(node['mid']), end))

    for node in on_layer('curve'):
        controls = [point(p) for p in node['pts'].find_all('xy')] if node['pts'] else []
        if len(controls) == 4:
            points = _bezier_points(*controls)
            loose.extend(line_segment(a, b) for a, b in zip(points, points[1:]))


def _transform_segment(segment, transform):
    if segment['type'] == 'line':
        return line_segment(transform(segment['start']), transform(segment['end']))
    return arc_segment(transform(segment['start']), transform(segment['mid']),
                       transform(segment['end']))


def _polygon_contour(node, point) -> list[dict]:
    """Contour of a polygon whose points may be mixed with arcs, in file order."""
    contour = []
    first = last = None
    for child in (node['pts'].children if node['pts'] else []):
        name = getattr(child, 'name', None)
        if name == 'xy':
            start = end = point(child)
            arc = None
        elif name == 'arc' and child['start'] and child['end']:
            arc = arc_segment(point(child['start']), point(child['mid']), point(child['end']))
            start, end = arc['start'], arc['end']
        else:
            continue
        if last is None:
            first = start
        elif math.dist(last, start) > 1e-9:
            contour.append(line_segment(last, start))
        if arc:
            contour.append(arc)
        last = end
    if last is not None and math.dist(last, first) > 1e-9:
        contour.append(line_segment(last, first))
    return contour


def _rectangle_contour(corner_a: Point, corner_b: Point, radius: float = 0.0) -> list[dict]:
    """Contour of a rectangle, with quarter-circle corners when *radius* > 0."""
    (x1, y1), (x2, y2) = corner_a, corner_b
    if radius <= 0:
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        return [line_segment(corners[i], corners[(i + 1) % 4]) for i in range(4)]

    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    r = min(radius, (x2 - x1) / 2, (y2 - y1) / 2)
    k = r * (1 - math.sqrt(0.5))  # inset of an arc's midpoint from the corner
    contour = [
        line_segment((x1 + r, y1), (x2 - r, y1)),
        arc_segment((x2 - r, y1), (x2 - k, y1 + k), (x2, y1 + r)),
        line_segment((x2, y1 + r), (x2, y2 - r)),
        arc_segment((x2, y2 - r), (x2 - k, y2 - k), (x2 - r, y2)),
        line_segment((x2 - r, y2), (x1 + r, y2)),
        arc_segment((x1 + r, y2), (x1 + k, y2 - k), (x1, y2 - r)),
        line_segment((x1, y2 - r), (x1, y1 + r)),
        arc_segment((x1, y1 + r), (x1 + k, y1 + k), (x1 + r, y1)),
    ]
    # A radius of half the side leaves no straight part on that side
    return [s for s in contour if math.dist(s['start'], s['end']) > 1e-9]


def _bezier_points(p0: Point, p1: Point, p2: Point, p3: Point) -> list[Point]:
    """Sample a cubic Bezier curve roughly every 0.25 mm."""
    length = math.dist(p0, p1) + math.dist(p1, p2) + math.dist(p2, p3)
    count = min(128, max(8, math.ceil(length / 0.25)))
    points = []
    for i in range(count + 1):
        t = i / count
        u = 1 - t
        b0, b1, b2, b3 = u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t
        points.append((b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
                       b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1]))
    return points


def chain_segments(segments: list[dict]) -> list[list[dict]]:
    """Join loose segments end to end and return every closed loop."""
    def touching(p, q):
        return abs(p[0] - q[0]) < JOIN_TOLERANCE_MM and abs(p[1] - q[1]) < JOIN_TOLERANCE_MM

    def reverse(seg):
        return {**seg, 'start': seg['end'], 'end': seg['start']}

    remaining = list(segments)
    loops = []
    while remaining:
        chain = [remaining.pop(0)]
        extended = True
        while extended:
            extended = False
            head, tail = chain[0]['start'], chain[-1]['end']
            for i, seg in enumerate(remaining):
                if touching(seg['start'], tail):
                    chain.append(seg)
                elif touching(seg['end'], tail):
                    chain.append(reverse(seg))
                elif touching(seg['end'], head):
                    chain.insert(0, seg)
                elif touching(seg['start'], head):
                    chain.insert(0, reverse(seg))
                else:
                    continue
                remaining.pop(i)
                extended = True
                break

        closed = touching(chain[0]['start'], chain[-1]['end'])
        if closed and (len(chain) >= 3 or (len(chain) == 2 and has_arcs(chain))):
            loops.append(chain)
    return loops
