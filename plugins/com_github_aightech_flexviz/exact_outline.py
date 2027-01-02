"""
Lines and true arcs around each board region.

The board is cut at the bends as a polygon, where arcs are short chords. This
module finds which chords belong to which arc, and joins them to one arc again.
Where a fold line cuts an arc, the corner moves from the chord to the arc.
"""

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Optional

try:
    from .board_shapes import arc_points, circle_from_points
    from .polygon_ops import signed_area
except ImportError:
    from board_shapes import arc_points, circle_from_points
    from polygon_ops import signed_area

# Largest distance (mm) between an arc and its chords while the board is cut
CUT_SAGITTA_MM = 0.01

# Points closer than this (mm) are one point
SAME_POINT_MM = 1e-3

# Ends of segments closer than this (mm) were meant to touch
LARGEST_GAP_MM = 0.05


@dataclass
class Edge:
    """A line, or an arc when it has a middle point."""
    start: tuple
    end: tuple
    mid: Optional[tuple] = None
    center: Optional[tuple] = None
    radius: float = 0.0

    @property
    def sweep(self) -> float:
        """Angle of the arc, positive when counter-clockwise."""
        angles = [math.atan2(p[1] - self.center[1], p[0] - self.center[0]) for p in (self.start, self.mid, self.end)]
        to_mid, to_end = ((a - angles[0]) % (2 * math.pi) for a in angles[1:])
        return to_end if to_mid < to_end else to_end - 2 * math.pi

    def point(self, t: float):
        """Point at a fraction of the edge. Fractions outside 0 to 1 extend it."""
        if self.mid is None:
            return tuple(a + t * (b - a) for a, b in zip(self.start, self.end))
        angle = math.atan2(self.start[1] - self.center[1], self.start[0] - self.center[0]) + t * self.sweep
        return _on_circle((*self.center, self.radius), angle)


@dataclass
class Contour:
    """A closed shape: its polygon, and the circles (x, y, radius) that it has arcs of."""
    vertices: list
    circles: list


def exact_contour(vertices, segments) -> Contour:
    """Polygon with fine chords for a shape drawn with lines and arcs.

    Args:
        vertices: The shape as a polygon, used when there are no usable segments
        segments: Its lines and arcs, as objects or as dicts, in any order
    """
    chain = _chain([_as_dict(s) for s in segments or []])
    if not chain:
        return Contour([tuple(v[:2]) for v in vertices], [])
    points, circles = [], []
    for segment in chain:
        if segment["type"] == "arc" and segment["center"]:
            circles.append((*segment["center"], segment["radius"]))
            points += arc_points(segment, CUT_SAGITTA_MM)[:-1]
        else:
            points.append(segment["start"])
    return Contour(points, circles)


def _as_dict(segment) -> dict:
    get = segment.get if isinstance(segment, dict) else lambda name: getattr(segment, name, None)
    return {name: get(name) for name in ("type", "start", "mid", "end")}


def _chain(segments) -> list:
    """Segments in order around the shape, with the gaps between them closed."""
    left = [s for s in segments if s["mid"] or math.dist(s["start"], s["end"]) > SAME_POINT_MM]
    if not left:
        return []
    chain = [left.pop(0)]
    while left:
        end = chain[-1]["end"]
        index, backwards = min(((i, b) for i in range(len(left)) for b in (False, True)),
                               key=lambda c: math.dist(end, left[c[0]]["end" if c[1] else "start"]))
        segment = left.pop(index)
        if backwards:
            segment["start"], segment["end"] = segment["end"], segment["start"]
        if math.dist(end, segment["start"]) > LARGEST_GAP_MM:
            return []
        segment["start"] = end
        chain.append(segment)
    if len(chain) == 1 or math.dist(chain[-1]["end"], chain[0]["start"]) > LARGEST_GAP_MM:
        return []
    chain[-1]["end"] = chain[0]["start"]
    for segment in chain:
        segment["center"], segment["radius"] = (
            circle_from_points(segment["start"], segment["mid"], segment["end"]) if segment["mid"] else (None, 0.0))
    return chain


class Points:
    """Gives points that are almost equal the same number."""

    def __init__(self):
        self.all: list = []
        self._cells: dict = {}

    def number(self, point) -> int:
        cx, cy = (math.floor(v / SAME_POINT_MM) for v in point)
        for x in (cx - 1, cx, cx + 1):
            for y in (cy - 1, cy, cy + 1):
                for n in self._cells.get((x, y), ()):
                    if math.dist(self.all[n], point) < SAME_POINT_MM:
                        return n
        self.all.append(tuple(point))
        self._cells.setdefault((cx, cy), []).append(len(self.all) - 1)
        return len(self.all) - 1

    def move(self, number: int, point):
        self.all[number] = tuple(point)
        self._cells.setdefault(tuple(math.floor(v / SAME_POINT_MM) for v in point), []).append(number)


def region_loops(regions, contours, points: Points) -> list:
    """Edges around each region: for each region, its outline and then its holes.

    Outlines go counter-clockwise and holes clockwise. Regions that touch have
    the same corners along the line between them.
    """
    circles = []
    for circle in (c for contour in contours for c in contour.circles):
        if not any(math.dist(circle, other) < 1e-6 for other in circles):
            circles.append(circle)
    drawn = {points.number(v) for contour in contours for v in contour.vertices}
    chords = []
    for region in regions:
        loops = []
        for i, polygon in enumerate([region.outline, *region.holes]):
            numbers = [points.number(p) for p in polygon]
            numbers = [n for n, before in zip(numbers, numbers[-1:] + numbers[:-1]) if n != before]
            if len(numbers) >= 3:
                if (signed_area([points.all[n] for n in numbers]) > 0) != (i == 0):
                    numbers.reverse()
                loops.append([(a, b, _circle_of(points.all[a], points.all[b], circles))
                              for a, b in zip(numbers, numbers[1:] + numbers[:1])])
        chords.append(loops)

    _add_missing_corners(chords, points)
    moved = {}
    for loop in (loop for loops in chords for loop in loops):
        for before, after in zip(loop[-1:] + loop[:-1], loop):
            corner = after[0]
            if corner not in drawn and (before[2] is None) != (after[2] is None):
                line, circle = (before, after[2]) if before[2] is None else (after, before[2])
                moved.setdefault(corner, _line_meets_circle(points.all[line[0]], points.all[line[1]], circle,
                                                            points.all[corner]))
    for corner, position in moved.items():
        points.move(corner, position)
    return [[_join_arcs(loop, points) for loop in loops] for loops in chords]


def _circle_of(a, b, circles):
    """The circle that a chord belongs to, if any."""
    middle = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    best, best_error = None, 1.5 * CUT_SAGITTA_MM
    for circle in circles:
        x, y, radius = circle
        if abs(a[0] - x) > radius + 1 or abs(a[1] - y) > radius + 1:
            continue
        # The middle of a chord is the farthest from the arc, so this tells an arc
        # from a fold line between two points of the same circle
        error = max(abs(math.hypot(px - x, py - y) - radius) for px, py in (a, b, middle))
        if error < best_error and _is_chord(a, b, circle):
            best, best_error = circle, error
    return best


def _is_chord(a, b, circle) -> bool:
    """False for a short line that only touches the circle."""
    x, y, radius = circle
    middle = ((a[0] + b[0]) / 2 - x, (a[1] + b[1]) / 2 - y)
    length = math.dist(a, b)
    across = abs(middle[0] * (b[0] - a[0]) + middle[1] * (b[1] - a[1]))
    return across <= 0.2 * length * math.hypot(*middle) + 1e-9


def _add_missing_corners(chords, points):
    """Split the lines of a region where only its neighbour has a corner."""
    count = {}
    for loop in (loop for loops in chords for loop in loops):
        for a, b, _ in loop:
            count[frozenset((a, b))] = count.get(frozenset((a, b)), 0) + 1
    single = [pair for pair, n in count.items() if n == 1]
    corners = sorted({n for pair in single for n in pair}, key=lambda n: points.all[n][0])
    xs = [points.all[n][0] for n in corners]
    for loop in (loop for loops in chords for loop in loops):
        split = []
        for a, b, circle in loop:
            inside = []
            if circle is None and count[frozenset((a, b))] == 1:
                inside = _corners_on_line(a, b, corners, xs, points)
            stops = [a, *inside, b]
            split += [(p, q, circle) for p, q in zip(stops, stops[1:])]
        loop[:] = split


def _corners_on_line(a, b, corners, xs, points):
    (ax, ay), (bx, by) = points.all[a], points.all[b]
    length = math.hypot(bx - ax, by - ay)
    found = []
    first, last = bisect_left(xs, min(ax, bx) - SAME_POINT_MM), bisect_right(xs, max(ax, bx) + SAME_POINT_MM)
    for n in corners[first:last]:
        px, py = points.all[n][0] - ax, points.all[n][1] - ay
        along = (px * (bx - ax) + py * (by - ay)) / length
        beside = (px * (by - ay) - py * (bx - ax)) / length
        if SAME_POINT_MM < along < length - SAME_POINT_MM and abs(beside) < SAME_POINT_MM / 10:
            found.append((along, n))
    return [n for _, n in sorted(found)]


def _line_meets_circle(a, b, circle, near):
    """Crossing of the line through a and b with the circle, next to a point."""
    x, y, radius = circle
    length = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    foot = (x - a[0]) * ux + (y - a[1]) * uy
    beside2 = radius ** 2 - (x - a[0] - foot * ux) ** 2 - (y - a[1] - foot * uy) ** 2
    if beside2 < 0:
        return near
    crossings = [(a[0] + t * ux, a[1] + t * uy) for t in (foot - math.sqrt(beside2), foot + math.sqrt(beside2))]
    nearest = min(crossings, key=lambda p: math.dist(p, near))
    return nearest if math.dist(nearest, near) < 20 * CUT_SAGITTA_MM else near


def _join_arcs(loop, points) -> list:
    """One loop of edges, with one edge for each arc and two for a whole circle."""
    runs = []
    for a, b, circle in loop:
        turn = _turn(points.all[a], points.all[b], circle) if circle else 0.0
        if runs and circle and runs[-1][2] == circle and runs[-1][3] * turn > 0:
            runs[-1][1], runs[-1][3] = b, runs[-1][3] + turn
        else:
            runs.append([a, b, circle, turn])
    if len(runs) > 1 and runs[0][2] and runs[0][2] == runs[-1][2] and runs[0][3] * runs[-1][3] > 0:
        last = runs.pop()
        runs[0][0], runs[0][3] = last[0], runs[0][3] + last[3]

    edges = []
    for a, b, circle, turn in runs:
        start, end = points.all[a], points.all[b]
        if circle is None:
            edges.append(Edge(start, end))
            continue
        angle = math.atan2(start[1] - circle[1], start[0] - circle[0])
        if a == b:
            opposite = _on_circle(circle, angle + math.pi)
            for p, q, quarter in ((start, opposite, turn / 4), (opposite, start, 3 * turn / 4)):
                edges.append(Edge(p, q, _on_circle(circle, angle + quarter), circle[:2], circle[2]))
            continue
        mid = _on_circle(circle, angle + turn / 2)
        center, radius = circle_from_points(start, mid, end)  # exact at both ends
        edges.append(Edge(start, end, mid, center, radius) if center and radius < 1e5 else Edge(start, end))
    return edges


def _turn(a, b, circle) -> float:
    """Angle from a to b around the circle, between -180 and 180 degrees."""
    angle = (math.atan2(b[1] - circle[1], b[0] - circle[0]) - math.atan2(a[1] - circle[1], a[0] - circle[0]))
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _on_circle(circle, angle):
    return circle[0] + circle[2] * math.cos(angle), circle[1] + circle[2] * math.sin(angle)
