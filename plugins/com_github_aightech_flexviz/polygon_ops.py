"""
Shared polygon utility functions.

Consolidated from mesh.py and planar_subdivision.py to eliminate duplication.
"""

import math

# Type aliases
Point = tuple[float, float]
Polygon = list[Point]


def signed_area(polygon: Polygon) -> float:
    """
    Calculate signed area of polygon using shoelace formula.

    Returns:
        Positive for CCW winding, negative for CW winding.
    """
    n = len(polygon)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += polygon[i][0] * polygon[j][1]
        area -= polygon[j][0] * polygon[i][1]
    return area / 2.0


def ensure_ccw(polygon: Polygon) -> Polygon:
    """Ensure polygon has counter-clockwise winding order."""
    if signed_area(polygon) < 0:
        return list(reversed(polygon))
    return list(polygon)


def ensure_cw(polygon: Polygon) -> Polygon:
    """Ensure polygon has clockwise winding order."""
    if signed_area(polygon) > 0:
        return list(reversed(polygon))
    return list(polygon)


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """
    Check if point is inside polygon using ray casting algorithm.

    Args:
        point: (x, y) coordinates
        polygon: List of (x, y) vertices

    Returns:
        True if point is inside polygon.
    """
    x, y = point
    n = len(polygon)
    inside = False

    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i

    return inside


def cross_product_2d(o: Point, a: Point, b: Point) -> float:
    """
    Cross product of vectors OA and OB.
    Positive = B is to the left of OA (CCW turn)
    Negative = B is to the right of OA (CW turn)
    """
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def is_convex_vertex(prev_v: Point, curr_v: Point, next_v: Point) -> bool:
    """
    Check if curr_v is a convex vertex (interior angle < 180 degrees).
    For CCW polygon, convex means cross product > 0.
    """
    return cross_product_2d(prev_v, curr_v, next_v) > 0


def is_reflex_vertex_pts(prev_v: Point, curr_v: Point, next_v: Point) -> bool:
    """
    Check if curr_v is a reflex vertex (interior angle > 180 degrees).
    For CCW polygon, reflex means cross product < 0.
    """
    return cross_product_2d(prev_v, curr_v, next_v) < 0


def point_in_triangle(p: Point, a: Point, b: Point, c: Point) -> bool:
    """Check if point p is inside triangle abc."""
    d1 = cross_product_2d(a, b, p)
    d2 = cross_product_2d(b, c, p)
    d3 = cross_product_2d(c, a, p)

    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)

    return not (has_neg and has_pos)


def points_equal(p1: Point, p2: Point, eps: float = 1e-9) -> bool:
    """Check if two points are equal within tolerance."""
    return abs(p1[0] - p2[0]) < eps and abs(p1[1] - p2[1]) < eps


def polygon_centroid(polygon: Polygon) -> Point:
    """Calculate centroid of a polygon."""
    if len(polygon) == 0:
        return (0.0, 0.0)
    cx = sum(v[0] for v in polygon) / len(polygon)
    cy = sum(v[1] for v in polygon) / len(polygon)
    return (cx, cy)


def get_interior_test_point(region: Polygon) -> Point:
    """
    Get a point that is definitely inside the region.

    Uses the midpoint of an edge, offset slightly inward based on winding order.
    Falls back to centroid if edge-based method fails.
    """
    if len(region) < 3:
        return polygon_centroid(region)

    area = signed_area(region)

    # Try multiple edges to find a good test point
    for i in range(len(region)):
        p1 = region[i]
        p2 = region[(i + 1) % len(region)]

        # Midpoint of edge
        mid_x = (p1[0] + p2[0]) / 2
        mid_y = (p1[1] + p2[1]) / 2

        # Edge direction
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.sqrt(dx * dx + dy * dy)
        if length < 1e-10:
            continue

        # Normal direction (perpendicular to edge)
        # For CCW polygon (positive area), inward is to the left: (-dy, dx)
        # For CW polygon (negative area), inward is to the right: (dy, -dx)
        if area > 0:
            nx, ny = -dy / length, dx / length
        else:
            nx, ny = dy / length, -dx / length

        # Offset slightly inward
        offset = min(length * 0.01, 0.1)
        test_x = mid_x + nx * offset
        test_y = mid_y + ny * offset

        # Verify this point is inside the region
        if point_in_polygon((test_x, test_y), region):
            return (test_x, test_y)

    # Fallback to centroid
    return polygon_centroid(region)


def segments_intersect(p1: Point, p2: Point, p3: Point, p4: Point, touching: bool = True) -> bool:
    """
    Check if segment (p1, p2) intersects segment (p3, p4).

    Args:
        touching: Also count segments that only touch or overlap along a line
    """
    # Most pairs are far apart, which is much quicker to see from their extents
    for axis in (0, 1):
        a, b, c, d = p1[axis], p2[axis], p3[axis], p4[axis]
        if (a if a > b else b) + 2e-9 < (c if c < d else d) or (c if c > d else d) + 2e-9 < (a if a < b else b):
            return False
    d1, d2 = cross_product_2d(p3, p4, p1), cross_product_2d(p3, p4, p2)
    d3, d4 = cross_product_2d(p1, p2, p3), cross_product_2d(p1, p2, p4)
    if min(d1, d2) < 0 < max(d1, d2) and min(d3, d4) < 0 < max(d3, d4):
        return True

    def on_segment(distance, a, q, b):
        return (abs(distance) < 1e-9
                and min(a[0], b[0]) <= q[0] + 1e-9 <= max(a[0], b[0]) + 1e-9
                and min(a[1], b[1]) <= q[1] + 1e-9 <= max(a[1], b[1]) + 1e-9)

    return touching and (on_segment(d1, p3, p1, p4) or on_segment(d2, p3, p2, p4)
                         or on_segment(d3, p1, p3, p2) or on_segment(d4, p1, p4, p2))
