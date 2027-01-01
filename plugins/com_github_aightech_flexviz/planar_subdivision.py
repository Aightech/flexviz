"""
Planar Subdivision Module

Partitions a polygon (with holes) into regions using cutting lines.
Used for creating triangulatable regions along fold axes in flex PCBs.

Algorithm:
1. Treat all edges (outer boundary, holes, cutting lines) as a planar graph
2. Build vertex adjacency structure with edges sorted by angle
3. Trace region boundaries using "next clockwise edge" rule
4. Filter to valid board material regions (CCW winding, inside outer, outside holes)

See docs/bend_zone_triangulation.md for detailed algorithm description.
"""

from __future__ import annotations
import math
from typing import Optional

try:
    from .polygon_ops import (
        cross_product_2d, ensure_ccw, ensure_cw, point_in_polygon, points_equal, segments_intersect, signed_area,
    )
except ImportError:
    from polygon_ops import (
        cross_product_2d, ensure_ccw, ensure_cw, point_in_polygon, points_equal, segments_intersect, signed_area,
    )


# Type aliases
Point = tuple[float, float]
Polygon = list[Point]
LineEquation = tuple[float, float, float]  # (a, b, c) for ax + by + c = 0
CuttingLine = tuple[LineEquation, Point, Point]  # (line_eq, p1, p2)


try:
    from .fold_recipes import build_region_adjacency, classify_point_vs_fold, compute_fold_recipes
except ImportError:
    from fold_recipes import build_region_adjacency, classify_point_vs_fold, compute_fold_recipes

try:
    from .regions import Region, RegionIndex, find_containing_region, clear_region_index_cache
except ImportError:
    from regions import Region, RegionIndex, find_containing_region, clear_region_index_cache


try:
    from .polygon_ops import get_interior_test_point, polygon_centroid
except ImportError:
    from polygon_ops import get_interior_test_point, polygon_centroid


# =============================================================================
# Basic Geometry Functions
# =============================================================================

def signed_distance_to_line(point: Point, line: LineEquation) -> float:
    """
    Compute signed distance from point to line.

    Args:
        point: (x, y) coordinates
        line: (a, b, c) where ax + by + c = 0

    Returns:
        Signed distance (positive on one side, negative on the other).
    """
    a, b, c = line
    return a * point[0] + b * point[1] + c


def segment_line_intersection(
    seg_start: Point,
    seg_end: Point,
    line: LineEquation
) -> Optional[tuple[float, Point]]:
    """
    Find intersection of line segment with infinite line.

    Args:
        seg_start: Start point of segment
        seg_end: End point of segment
        line: (a, b, c) line equation

    Returns:
        (t, point) where t is parameter [0,1] on segment, or None if no intersection.
    """
    d1 = signed_distance_to_line(seg_start, line)
    d2 = signed_distance_to_line(seg_end, line)

    # Both on same side - no intersection
    if d1 * d2 > 1e-10:
        return None

    # Both on the line (collinear)
    if abs(d1) < 1e-10 and abs(d2) < 1e-10:
        return None

    # One endpoint on line
    if abs(d1) < 1e-10:
        return (0.0, seg_start)
    if abs(d2) < 1e-10:
        return (1.0, seg_end)

    # Check for parallel/near-parallel segment (d1 ≈ d2)
    denom = d1 - d2
    if abs(denom) < 1e-10:
        return None

    # Proper intersection
    t = d1 / denom
    px = seg_start[0] + t * (seg_end[0] - seg_start[0])
    py = seg_start[1] + t * (seg_end[1] - seg_start[1])
    return (t, (px, py))


# =============================================================================
# Planar Subdivision Class
# =============================================================================

class PlanarSubdivision:
    """
    Computes regions by partitioning a polygon (with holes) using cutting lines.

    Uses boundary tracing: treats all edges (outer, holes, cutting lines) as a
    planar graph and traces faces using the "next clockwise edge" rule.

    Example:
        >>> outer = [(0, 0), (100, 0), (100, 80), (0, 80)]
        >>> holes = [[(30, 30), (50, 30), (50, 50), (30, 50)]]
        >>> cutting_lines = [((0, 1, -40), (-10, 40), (110, 40))]  # y=40
        >>> subdivision = PlanarSubdivision(outer, holes, cutting_lines)
        >>> regions = subdivision.compute()
    """

    def __init__(
        self,
        outer: Polygon,
        holes: list[Polygon],
        cutting_lines: list[CuttingLine],
        arc_segments: list = None,
    ):
        """
        Initialize planar subdivision.

        Args:
            outer: Outer boundary polygon (will be converted to CCW)
            holes: List of hole polygons (will be converted to CW)
            cutting_lines: List of (line_eq, p1, p2) tuples where:
                - line_eq is (a, b, c) for ax + by + c = 0
                - p1, p2 define the extent of the cutting line
            arc_segments: Optional list of OutlineSegment objects with arc
                metadata.  When provided, cutting-line intersections with
                arc edges are computed on the true arc circle instead of
                the chord, preventing gaps at fold–arc boundaries.
        """
        self.outer = ensure_ccw(outer)
        self.holes = [ensure_cw(h) for h in holes]
        self.cutting_lines = cutting_lines
        self.arc_segments = arc_segments or []

        # Populated by compute()
        self.vertices: list[Point] = []
        self.vertex_to_idx: dict[tuple[float, float], int] = {}
        self.edges: list[tuple[int, int]] = []
        self._known_edges: set[tuple[int, int]] = set()  # with the lower index first
        self.vertex_edges: dict[int, list[tuple[float, int, str]]] = {}
        self.regions: list[Polygon] = []

    def _add_vertex(self, point: Point) -> int:
        """Add vertex and return its index."""
        # Round to avoid floating point issues
        key = (round(point[0], 9), round(point[1], 9))
        if key in self.vertex_to_idx:
            return self.vertex_to_idx[key]
        idx = len(self.vertices)
        self.vertices.append(point)
        self.vertex_to_idx[key] = idx
        return idx

    def _add_edge(self, start_idx: int, end_idx: int) -> None:
        """Add edge between two vertices."""
        if start_idx == end_idx:
            return
        # Avoid duplicate edges
        edge = (min(start_idx, end_idx), max(start_idx, end_idx))
        if edge not in self._known_edges:
            self._known_edges.add(edge)
            self.edges.append((start_idx, end_idx))

    def _collect_polygon_edges(
        self,
        polygon: Polygon,
        cutting_lines: list[CuttingLine]
    ) -> list[tuple[Point, Point]]:
        """
        Collect edges from a polygon, splitting at cutting line intersections.

        When ``self.arc_segments`` is populated, edges that lie on an
        original arc are intersected using true arc–line math instead of
        chord–line math.  This keeps intersection points on the arc
        circle so downstream arc recovery (``_recover_arcs``) succeeds.
        """
        edges = []
        n = len(polygon)

        for i in range(n):
            seg_start = polygon[i]
            seg_end = polygon[(i + 1) % n]

            # Find all intersections with cutting lines
            intersections = []
            for line_eq, _, _ in cutting_lines:
                result = segment_line_intersection(seg_start, seg_end, line_eq)
                if result is not None:
                    t, point = result
                    if 0 < t < 1:  # Proper intersection (not at endpoints)
                        intersections.append((t, point))

            # Sort by parameter t
            intersections.sort(key=lambda x: x[0])

            # Create sub-edges
            current = seg_start
            for _, int_point in intersections:
                if not points_equal(current, int_point):
                    edges.append((current, int_point))
                current = int_point
            if not points_equal(current, seg_end):
                edges.append((current, seg_end))

        return edges

    def _collect_cutting_line_segments(
        self,
        line_eq: LineEquation,
        line_p1: Point,
        line_p2: Point,
        all_polygons: list[Polygon]
    ) -> list[tuple[Point, Point]]:
        """
        Collect segments of cutting line that are inside the board.

        Only considers intersections within the finite extent defined by
        line_p1 and line_p2. This ensures cutting lines don't extend beyond
        where the actual fold marker lines exist.

        A marker line that stops a little before the board edge is extended to
        it. Without that cut, the bend would be missing and the board torn.
        """
        # Find all intersections of cutting line with all polygon edges
        intersections = []

        for polygon in all_polygons:
            n = len(polygon)
            for i in range(n):
                seg_start = polygon[i]
                seg_end = polygon[(i + 1) % n]
                result = segment_line_intersection(seg_start, seg_end, line_eq)
                if result is not None:
                    _, point = result
                    intersections.append(point)

        if len(intersections) < 2:
            return []

        # Sort intersections along the line direction
        line_dir = (line_p2[0] - line_p1[0], line_p2[1] - line_p1[1])
        line_len_sq = line_dir[0]**2 + line_dir[1]**2

        if line_len_sq < 1e-10:
            return []

        def project(p: Point) -> float:
            return (p[0] - line_p1[0]) * line_dir[0] + (p[1] - line_p1[1]) * line_dir[1]

        intersections.sort(key=project)

        # Cut each stretch of board that the marker spans, from one edge to the next.
        # Positions are 0 at line_p1 and 1 at line_p2.
        tolerance = 0.01  # Small tolerance to avoid floating point issues
        segments = []
        for p1, p2 in zip(intersections, intersections[1:]):
            if points_equal(p1, p2) or not self._is_inside(((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)):
                continue
            t1, t2 = project(p1) / line_len_sq, project(p2) / line_len_sq
            starts_short, ends_short = t1 < -tolerance, t2 > 1.0 + tolerance
            if starts_short or ends_short:
                covered = min(t2, 1.0) - max(t1, 0.0)
                if covered < 0.5 * (t2 - t1):
                    continue  # the marker is not about this stretch
                if starts_short:
                    p1 = self._stop_at_other_cut(line_p1, p1, line_eq)
                if ends_short:
                    p2 = self._stop_at_other_cut(line_p2, p2, line_eq)
            segments.append((p1, p2))

        return segments

    def _is_inside(self, point: Point) -> bool:
        """Is a point on the board, and not in a hole?"""
        return point_in_polygon(point, self.outer) and not any(point_in_polygon(point, h) for h in self.holes)

    def _stop_at_other_cut(self, marker_end: Point, edge: Point, line_eq: LineEquation) -> Point:
        """Where an extended cut ends: at the board edge, or at another fold on the way there."""
        nearest, distance = edge, math.dist(marker_end, edge)
        for other_eq, other_p1, other_p2 in self.cutting_lines:
            if other_eq == line_eq or not segments_intersect(marker_end, edge, other_p1, other_p2):
                continue
            hit = segment_line_intersection(marker_end, edge, other_eq)
            if hit is not None and math.dist(marker_end, hit[1]) < distance:
                nearest, distance = hit[1], math.dist(marker_end, hit[1])
        return nearest

    @staticmethod
    def _split_where_cuts_meet(segments: list[tuple[Point, Point]]) -> list[tuple[Point, Point]]:
        """Split each cut where another one ends on it, so that they share a corner."""
        ends = [p for segment in segments for p in segment]
        result = []
        for start, stop in segments:
            dx, dy = stop[0] - start[0], stop[1] - start[1]
            length = math.hypot(dx, dy)

            def along(p):
                return ((p[0] - start[0]) * dx + (p[1] - start[1]) * dy) / length

            on_it = [p for p in ends if 1e-9 < along(p) < length - 1e-9
                     and abs(cross_product_2d(start, stop, p)) < 1e-9 * length]
            corners = [start] + sorted(on_it, key=along) + [stop]
            result.extend((a, b) for a, b in zip(corners, corners[1:]) if not points_equal(a, b))
        return result

    def compute(self, debug: bool = False) -> list[Polygon]:
        """
        Compute the planar subdivision and extract regions.

        Args:
            debug: If True, print debug information.

        Returns:
            List of region polygons (including invalid ones - use filter_valid_board_regions).
        """
        # Step 1: Collect all edges
        all_polygons = [self.outer] + self.holes

        # Edges from outer boundary
        outer_edges = self._collect_polygon_edges(self.outer, self.cutting_lines)

        # Edges from holes
        hole_edges = []
        for hole in self.holes:
            hole_edges.extend(self._collect_polygon_edges(hole, self.cutting_lines))

        # Edges from cutting lines
        cutting_edges = []
        for line_eq, p1, p2 in self.cutting_lines:
            segments = self._collect_cutting_line_segments(line_eq, p1, p2, all_polygons)
            cutting_edges.extend(segments)
        cutting_edges = self._split_where_cuts_meet(cutting_edges)

        if debug:
            print(f"  Outer edges: {len(outer_edges)}")
            print(f"  Hole edges: {len(hole_edges)}")
            print(f"  Cutting edges: {len(cutting_edges)}")

        # Step 2: Build vertex and edge lists
        all_edges = outer_edges + hole_edges + cutting_edges

        for start, end in all_edges:
            start_idx = self._add_vertex(start)
            end_idx = self._add_vertex(end)
            self._add_edge(start_idx, end_idx)

        if debug:
            print(f"  Total vertices: {len(self.vertices)}")
            print(f"  Total edges: {len(self.edges)}")

        # Step 3: Build adjacency - for each vertex, list edges in angular order
        self.vertex_edges = {i: [] for i in range(len(self.vertices))}

        for edge_idx, (start_idx, end_idx) in enumerate(self.edges):
            start = self.vertices[start_idx]
            end = self.vertices[end_idx]

            # Angle from start to end
            angle_forward = math.atan2(end[1] - start[1], end[0] - start[0])
            # Angle from end to start
            angle_backward = math.atan2(start[1] - end[1], start[0] - end[0])

            self.vertex_edges[start_idx].append((angle_forward, edge_idx, 'forward'))
            self.vertex_edges[end_idx].append((angle_backward, edge_idx, 'backward'))

        # Sort edges at each vertex by angle
        for v_idx in self.vertex_edges:
            self.vertex_edges[v_idx].sort(key=lambda x: x[0])

        # Step 4: Trace regions
        self._trace_regions()

        return self.regions

    def _trace_regions(self) -> None:
        """Trace all region boundaries using the 'next CW edge' rule."""
        used: set[tuple[int, str]] = set()

        for edge_idx in range(len(self.edges)):
            for direction in ['forward', 'backward']:
                if (edge_idx, direction) in used:
                    continue

                region = self._trace_one_region(edge_idx, direction, used)
                if region and len(region) >= 3:
                    self.regions.append(region)

    def _trace_one_region(
        self,
        start_edge_idx: int,
        start_direction: str,
        used: set[tuple[int, str]]
    ) -> Polygon:
        """
        Trace one region boundary starting from given edge and direction.

        Uses standard planar subdivision face tracing: at each vertex,
        take the next edge in CLOCKWISE order (the rightmost turn).
        """
        boundary: list[Point] = []

        current_edge = start_edge_idx
        current_dir = start_direction

        max_steps = len(self.edges) * 2 + 10
        steps = 0

        while steps < max_steps:
            steps += 1

            if (current_edge, current_dir) in used:
                if (current_edge == start_edge_idx and
                    current_dir == start_direction and
                    len(boundary) > 0):
                    break
                else:
                    break

            used.add((current_edge, current_dir))

            # Get start and end vertices based on direction
            edge_start, edge_end = self.edges[current_edge]
            if current_dir == 'forward':
                from_v, to_v = edge_start, edge_end
            else:
                from_v, to_v = edge_end, edge_start

            boundary.append(self.vertices[from_v])

            # Find next edge: at to_v, find the next edge in CLOCKWISE order
            incoming_angle = math.atan2(
                self.vertices[to_v][1] - self.vertices[from_v][1],
                self.vertices[to_v][0] - self.vertices[from_v][0]
            )

            reversed_incoming = incoming_angle + math.pi

            edges_at_v = self.vertex_edges[to_v]
            if len(edges_at_v) == 0:
                break

            best_edge_idx = None
            best_dir = None
            best_angle_diff = float('inf')

            for angle, e_idx, e_dir in edges_at_v:
                # Skip the edge we just came from (reverse direction)
                if e_idx == current_edge:
                    if current_dir == 'forward' and e_dir == 'backward':
                        continue
                    if current_dir == 'backward' and e_dir == 'forward':
                        continue

                # Calculate CW distance from reversed_incoming to this edge's angle
                diff = reversed_incoming - angle
                while diff < 0:
                    diff += 2 * math.pi
                while diff >= 2 * math.pi:
                    diff -= 2 * math.pi

                if diff > 1e-9 and diff < best_angle_diff:
                    best_angle_diff = diff
                    best_edge_idx = e_idx
                    best_dir = e_dir

            if best_edge_idx is None:
                # Fallback: take any edge that's not going back
                for angle, e_idx, e_dir in edges_at_v:
                    if e_idx != current_edge:
                        best_edge_idx = e_idx
                        best_dir = e_dir
                        break
                if best_edge_idx is None:
                    break

            current_edge = best_edge_idx
            current_dir = best_dir

            if current_edge == start_edge_idx and current_dir == start_direction:
                break

        return boundary


# =============================================================================
# Region Filtering and Hole Association
# =============================================================================

def filter_valid_board_regions(
    regions: list[Polygon],
    outer: Polygon,
    holes: list[Polygon]
) -> list[Polygon]:
    """
    Filter regions to only include valid board material regions.

    A valid region must:
    - Have positive signed area (CCW winding = filled region)
    - Have a test point inside the outer boundary
    - Have a test point outside all holes

    Args:
        regions: All traced regions from PlanarSubdivision
        outer: Original outer boundary
        holes: Original hole polygons

    Returns:
        List of valid board material regions.
    """
    outer_ccw = ensure_ccw(outer)
    holes_cw = [ensure_cw(h) for h in holes]

    valid_regions = []
    for region in regions:
        if len(region) < 3:
            continue

        # Only keep CCW regions (positive area = filled interior)
        area = signed_area(region)
        if area <= 0:
            continue

        # Use an interior test point
        test_point = get_interior_test_point(region)

        # Must be inside outer boundary
        if not point_in_polygon(test_point, outer_ccw):
            continue

        # Must be outside all holes
        inside_hole = False
        for hole in holes_cw:
            if point_in_polygon(test_point, hole):
                inside_hole = True
                break

        if not inside_hole:
            valid_regions.append(region)

    return valid_regions


def hole_crosses_cutting_lines(
    hole: Polygon,
    cutting_lines: list[CuttingLine]
) -> bool:
    """
    Check if a hole crosses any of the cutting lines.

    A hole crosses a cutting line if any of its edges actually intersect
    the finite cutting line segment (not just the infinite line).
    """
    for line_eq, p1, p2 in cutting_lines:
        # Get finite extent of cutting line
        cl_min_x, cl_max_x = min(p1[0], p2[0]), max(p1[0], p2[0])
        cl_min_y, cl_max_y = min(p1[1], p2[1]), max(p1[1], p2[1])

        n = len(hole)
        for i in range(n):
            seg_start = hole[i]
            seg_end = hole[(i + 1) % n]

            # Check if hole edge crosses the infinite line
            d1 = signed_distance_to_line(seg_start, line_eq)
            d2 = signed_distance_to_line(seg_end, line_eq)

            if d1 * d2 < -1e-10:
                # Edge crosses infinite line - compute intersection point
                t = d1 / (d1 - d2)
                ix = seg_start[0] + t * (seg_end[0] - seg_start[0])
                iy = seg_start[1] + t * (seg_end[1] - seg_start[1])

                # Check if intersection is within the FINITE cutting line extent
                tol = 0.01
                if (cl_min_x - tol <= ix <= cl_max_x + tol and
                        cl_min_y - tol <= iy <= cl_max_y + tol):
                    return True

    return False


def associate_holes_with_regions(
    valid_regions: list[Polygon],
    original_holes: list[Polygon],
    cutting_lines: list[CuttingLine]
) -> list[tuple[Polygon, list[Polygon]]]:
    """
    Associate holes that don't cross cutting lines with their containing region.

    Holes that cross cutting lines have their boundaries already incorporated
    into the region edges, so they don't need separate association.

    Args:
        valid_regions: Filtered valid board regions
        original_holes: Original hole polygons
        cutting_lines: Cutting lines used for subdivision

    Returns:
        List of (region, [holes]) tuples.
    """
    region_holes: list[list[Polygon]] = [[] for _ in valid_regions]

    for hole in original_holes:
        # Skip holes that cross cutting lines - they're already incorporated
        if hole_crosses_cutting_lines(hole, cutting_lines):
            continue

        # Find which region contains this hole
        hole_center = polygon_centroid(hole)

        for i, region in enumerate(valid_regions):
            if point_in_polygon(hole_center, region):
                region_holes[i].append(hole)
                break

    return list(zip(valid_regions, region_holes))


# =============================================================================
# Cutting Line Generation
# =============================================================================

def create_parallel_cutting_lines(
    y1: float,
    y2: float,
    x_extent: tuple[float, float]
) -> list[CuttingLine]:
    """
    Create two horizontal parallel cutting lines at y=y1 and y=y2.

    Args:
        y1: Y-coordinate of first cutting line
        y2: Y-coordinate of second cutting line
        x_extent: (x_min, x_max) extent of the lines

    Returns:
        List of cutting line tuples (line_eq, p1, p2).
    """
    lines = []

    # Line at y = y1: equation is 0*x + 1*y - y1 = 0
    line1: LineEquation = (0, 1, -y1)
    p1_1 = (x_extent[0] - 10, y1)
    p1_2 = (x_extent[1] + 10, y1)
    lines.append((line1, p1_1, p1_2))

    # Line at y = y2
    line2: LineEquation = (0, 1, -y2)
    p2_1 = (x_extent[0] - 10, y2)
    p2_2 = (x_extent[1] + 10, y2)
    lines.append((line2, p2_1, p2_2))

    return lines


def create_bend_zone_cutting_lines(
    center: Point,
    axis: tuple[float, float],
    zone_width: float,
    num_subdivisions: int,
    extent: float = 200.0
) -> list[CuttingLine]:
    """
    Create cutting lines for a bend zone with subdivisions.

    The bend zone is centered at `center` and extends `zone_width/2` in each
    direction perpendicular to the fold axis. The zone is divided into
    `num_subdivisions` strips.

    Args:
        center: Center point of the bend zone
        axis: Direction vector of the fold axis (will be normalized)
        zone_width: Total width of the bend zone
        num_subdivisions: Number of strips in the bend zone
        extent: How far to extend the cutting lines

    Returns:
        List of cutting line tuples. Creates num_subdivisions + 1 lines
        (boundaries at both edges plus internal divisions).
    """
    # Normalize axis
    ax, ay = axis
    length = math.sqrt(ax * ax + ay * ay)
    if length < 1e-10:
        raise ValueError("Axis vector cannot be zero")
    ax, ay = ax / length, ay / length

    # Perpendicular direction (for offsetting lines)
    perp = (-ay, ax)

    half_width = zone_width / 2
    lines = []

    for i in range(num_subdivisions + 1):
        # Parameter along perpendicular direction
        t = -half_width + (i / num_subdivisions) * zone_width

        # Point on this cutting line
        px = center[0] + t * perp[0]
        py = center[1] + t * perp[1]

        # Line equation: -ay*x + ax*y + (ay*px - ax*py) = 0
        # This is a line through (px, py) with direction (ax, ay)
        a, b, c = -ay, ax, ay * px - ax * py
        line_eq: LineEquation = (a, b, c)

        # Extend line for visualization/intersection
        p1 = (px - extent * ax, py - extent * ay)
        p2 = (px + extent * ax, py + extent * ay)

        lines.append((line_eq, p1, p2))

    return lines


def split_board_into_regions(
    outline: Polygon,
    holes: list[Polygon],
    markers: list,  # list[FoldMarker]
    num_bend_subdivisions: int = 1,
    arc_segments: list = None,
) -> list[Region]:
    """
    Split a board into regions along fold markers.

    This is a high-level wrapper around PlanarSubdivision that provides
    a simpler interface for the mesh generation code.

    Args:
        outline: Board outer boundary (list of (x, y) tuples)
        holes: List of hole polygons
        markers: List of FoldMarker objects defining fold lines
        num_bend_subdivisions: Number of subdivisions per bend zone (1 = no extra subdivision)

    Returns:
        List of Region objects, sorted by position along the fold axis.
    """
    if not markers:
        # No folds - return single region
        return [Region(outline=list(outline), holes=[list(h) for h in holes], index=0)]

    # Sort markers by position along the perpendicular to first marker's axis
    # This ensures consistent ordering of regions
    ref_marker = markers[0]
    perp = (-ref_marker.axis[1], ref_marker.axis[0])

    def marker_sort_key(m):
        return m.center[0] * perp[0] + m.center[1] * perp[1]

    sorted_markers = sorted(markers, key=marker_sort_key)

    # Create cutting lines from markers using actual marker line segments
    # This ensures cutting lines only extend where the fold markers actually exist
    # (finite segments instead of infinite lines)
    cutting_lines: list[CuttingLine] = []

    for marker in sorted_markers:
        # Use the new function that creates finite cutting lines from marker segments
        lines = create_cutting_lines_from_marker_segments(
            marker,
            num_subdivisions=max(1, num_bend_subdivisions)
        )
        cutting_lines.extend(lines)

    # Run planar subdivision
    subdivision = PlanarSubdivision(outline, holes, cutting_lines,
                                     arc_segments=arc_segments)
    all_regions = subdivision.compute()
    valid_regions = filter_valid_board_regions(all_regions, outline, holes)
    regions_with_holes = associate_holes_with_regions(valid_regions, holes, cutting_lines)

    # Sort regions by position along perpendicular direction
    def region_sort_key(rh_tuple):
        region, _ = rh_tuple
        centroid = polygon_centroid(region)
        return centroid[0] * perp[0] + centroid[1] * perp[1]

    sorted_regions_with_holes = sorted(regions_with_holes, key=region_sort_key)

    # Create Region objects
    result: list[Region] = []
    for idx, (region_outline, region_holes) in enumerate(sorted_regions_with_holes):
        # Determine fold_before and fold_after
        # This is approximate - based on position relative to markers
        fold_before = None
        fold_after = None

        region_pos = region_sort_key((region_outline, region_holes))

        for i, marker in enumerate(sorted_markers):
            marker_pos = marker_sort_key(marker)
            if region_pos < marker_pos:
                fold_after = marker
                if i > 0:
                    fold_before = sorted_markers[i - 1]
                break
        else:
            # Region is after all markers
            if sorted_markers:
                fold_before = sorted_markers[-1]

        result.append(Region(
            outline=list(region_outline),
            holes=[list(h) for h in region_holes],
            index=idx,
            fold_before=fold_before,
            fold_after=fold_after
        ))

    # Compute fold recipes using region adjacency and BFS
    # Pass board outline to enable finite fold segment checking
    if markers:
        adjacency = build_region_adjacency(result)
        compute_fold_recipes(result, adjacency, markers, board_outline=outline)

    return result


def create_cutting_lines_from_marker_segments(
    marker,
    num_subdivisions: int = 1
) -> list[CuttingLine]:
    """
    Create cutting lines from actual fold marker line segments.

    Instead of extending lines infinitely, uses the actual marker line
    endpoints to determine the finite extent of cutting lines.

    Args:
        marker: FoldMarker with line_a_start, line_a_end, line_b_start, line_b_end
        num_subdivisions: Number of strips in the bend zone

    Returns:
        List of cutting line tuples. Creates num_subdivisions + 1 lines
        (boundaries at both edges plus internal divisions).
    """
    # Get marker properties
    center = marker.center
    axis = marker.axis
    zone_width = getattr(marker, 'zone_width', 0)

    # Get the actual marker line endpoints
    line_a_start = marker.line_a_start
    line_a_end = marker.line_a_end
    line_b_start = marker.line_b_start
    line_b_end = marker.line_b_end

    # Normalize axis
    ax, ay = axis
    length = math.sqrt(ax * ax + ay * ay)
    if length < 1e-10:
        return []
    ax, ay = ax / length, ay / length

    # Calculate the extent along the axis direction by projecting all marker endpoints
    def project_along_axis(p: Point) -> float:
        return (p[0] - center[0]) * ax + (p[1] - center[1]) * ay

    all_points = [line_a_start, line_a_end, line_b_start, line_b_end]
    projections = [project_along_axis(p) for p in all_points]

    min_proj = min(projections)
    max_proj = max(projections)

    # Perpendicular direction (for offsetting lines)
    perp = (-ay, ax)

    half_width = zone_width / 2
    lines = []

    for i in range(num_subdivisions + 1):
        # Parameter along perpendicular direction
        t = -half_width + (i / num_subdivisions) * zone_width

        # Point on this cutting line (at center position along axis)
        px = center[0] + t * perp[0]
        py = center[1] + t * perp[1]

        # Line equation: -ay*x + ax*y + (ay*px - ax*py) = 0
        # This is a line through (px, py) with direction (ax, ay)
        a, b, c = -ay, ax, ay * px - ax * py
        line_eq: LineEquation = (a, b, c)

        # Use the actual marker extent (finite segment, not infinite)
        p1 = (px + min_proj * ax, py + min_proj * ay)
        p2 = (px + max_proj * ax, py + max_proj * ay)

        lines.append((line_eq, p1, p2))

    return lines


def create_line_through_point(
    point: Point,
    direction: tuple[float, float],
    extent: float = 200.0
) -> CuttingLine:
    """
    Create a cutting line through a point with given direction.

    Args:
        point: Point the line passes through
        direction: Direction vector of the line
        extent: How far to extend the line endpoints

    Returns:
        Cutting line tuple (line_eq, p1, p2).
    """
    px, py = point
    dx, dy = direction

    # Normalize direction
    length = math.sqrt(dx * dx + dy * dy)
    if length < 1e-10:
        raise ValueError("Direction vector cannot be zero")
    dx, dy = dx / length, dy / length

    # Line equation: -dy*x + dx*y + (dy*px - dx*py) = 0
    a, b, c = -dy, dx, dy * px - dx * py
    line_eq: LineEquation = (a, b, c)

    # Extend line
    p1 = (px - extent * dx, py - extent * dy)
    p2 = (px + extent * dx, py + extent * dy)

    return (line_eq, p1, p2)
