"""Works out which folds move each region, and in what order."""


from __future__ import annotations
from typing import Optional

try:
    from .polygon_ops import point_in_polygon
except ImportError:
    from polygon_ops import point_in_polygon


# Type aliases
Point = tuple[float, float]
Polygon = list[Point]
LineEquation = tuple[float, float, float]  # (a, b, c) for ax + by + c = 0
CuttingLine = tuple[LineEquation, Point, Point]  # (line_eq, p1, p2)


try:
    from .regions import (Region)
except ImportError:
    from regions import (Region)


# =============================================================================
# Region Adjacency and Fold Recipe Computation
# =============================================================================

def compute_fold_extent_on_board(
    fold_marker,
    board_outline: Polygon
) -> Optional[tuple[Point, Point]]:
    """
    Get the finite extent of a fold based on the actual marker line endpoints,
    but only if the fold actually intersects the board.

    Uses the fold marker's actual line endpoints (line_a and line_b) to determine
    the fold's reach. Returns None if the fold doesn't intersect the board.

    Args:
        fold_marker: FoldMarker with line_a_start, line_a_end, line_b_start, line_b_end
        board_outline: Board outline polygon

    Returns:
        (p1, p2) endpoints defining the fold's extent along its axis,
        or None if fold doesn't intersect the board
    """
    # Get all four endpoints of the fold marker lines
    marker_points = [
        fold_marker.line_a_start,
        fold_marker.line_a_end,
        fold_marker.line_b_start,
        fold_marker.line_b_end
    ]

    # Check if fold center is inside the board (most reliable check)
    center = fold_marker.center
    center_inside = point_in_polygon(center, board_outline)

    # Check if ANY marker point is inside the board
    any_inside = False
    for p in marker_points:
        if point_in_polygon(p, board_outline):
            any_inside = True
            break

    # Also check if marker lines cross the board outline
    marker_lines = [
        (fold_marker.line_a_start, fold_marker.line_a_end),
        (fold_marker.line_b_start, fold_marker.line_b_end)
    ]

    crosses_board = False
    for line_start, line_end in marker_lines:
        n = len(board_outline)
        for i in range(n):
            edge_start = board_outline[i]
            edge_end = board_outline[(i + 1) % n]
            if segments_intersect(line_start, line_end, edge_start, edge_end):
                crosses_board = True
                break
        if crosses_board:
            break

    # If fold doesn't touch the board at all, return None
    if not center_inside and not any_inside and not crosses_board:
        return None

    axis = fold_marker.axis
    # center already defined above

    # Project all points onto the fold axis to find extent
    def project_along_axis(p: Point) -> float:
        return (p[0] - center[0]) * axis[0] + (p[1] - center[1]) * axis[1]

    projections = [(project_along_axis(p), p) for p in marker_points]
    projections.sort(key=lambda x: x[0])

    # Get min and max extent points
    min_proj, _ = projections[0]
    max_proj, _ = projections[-1]

    # Convert back to actual points on the fold axis
    p1 = (
        center[0] + min_proj * axis[0],
        center[1] + min_proj * axis[1]
    )
    p2 = (
        center[0] + max_proj * axis[0],
        center[1] + max_proj * axis[1]
    )

    return (p1, p2)


def segments_intersect(
    p1: Point, p2: Point,
    p3: Point, p4: Point
) -> bool:
    """
    Check if line segment (p1, p2) intersects line segment (p3, p4).

    Uses cross product to determine if segments cross each other.
    """
    def cross(o: Point, a: Point, b: Point) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)

    # Check if segments straddle each other
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and \
       ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return True

    # Check for collinear cases (endpoint on segment)
    eps = 1e-9
    if abs(d1) < eps and _on_segment(p3, p1, p4):
        return True
    if abs(d2) < eps and _on_segment(p3, p2, p4):
        return True
    if abs(d3) < eps and _on_segment(p1, p3, p2):
        return True
    if abs(d4) < eps and _on_segment(p1, p4, p2):
        return True

    return False


def _on_segment(p: Point, q: Point, r: Point) -> bool:
    """Check if point q lies on segment pr."""
    return (min(p[0], r[0]) <= q[0] + 1e-9 <= max(p[0], r[0]) + 1e-9 and
            min(p[1], r[1]) <= q[1] + 1e-9 <= max(p[1], r[1]) + 1e-9)


def _edges_from_polygon(polygon: Polygon) -> set[tuple[tuple[float, float], tuple[float, float]]]:
    """Extract all edges from a polygon as normalized tuples (sorted endpoints)."""
    edges = set()
    n = len(polygon)
    for i in range(n):
        p1 = (round(polygon[i][0], 6), round(polygon[i][1], 6))
        p2 = (round(polygon[(i + 1) % n][0], 6), round(polygon[(i + 1) % n][1], 6))
        # Normalize edge direction for comparison
        edge = (min(p1, p2), max(p1, p2))
        edges.add(edge)
    return edges


def build_region_adjacency(regions: list[Region]) -> dict[int, list[int]]:
    """
    Build adjacency list for regions based on shared edges.

    Two regions are adjacent if they share at least one edge.

    Args:
        regions: List of Region objects

    Returns:
        Dictionary mapping region index to list of adjacent region indices.
    """
    # Extract edges for each region
    region_edges: list[set] = []
    for region in regions:
        edges = _edges_from_polygon(region.outline)
        region_edges.append(edges)

    # Build adjacency by finding shared edges
    adjacency: dict[int, list[int]] = {r.index: [] for r in regions}

    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            # Check if regions share any edge
            shared = region_edges[i] & region_edges[j]
            if shared:
                adjacency[regions[i].index].append(regions[j].index)
                adjacency[regions[j].index].append(regions[i].index)

    return adjacency


def classify_point_vs_fold(point: Point, fold_marker) -> str:
    """
    Classify a point relative to a fold marker.

    Args:
        point: (x, y) coordinates
        fold_marker: FoldMarker object with center, axis, zone_width

    Returns:
        "BEFORE", "IN_ZONE", or "AFTER"
    """
    # Get fold properties
    center = fold_marker.center
    axis = fold_marker.axis
    zone_width = getattr(fold_marker, 'zone_width', 0)
    half_width = zone_width / 2

    # Perpendicular direction
    perp = (-axis[1], axis[0])

    # Signed distance from fold center along perpendicular
    dx = point[0] - center[0]
    dy = point[1] - center[1]
    perp_dist = dx * perp[0] + dy * perp[1]

    if perp_dist < -half_width:
        return "BEFORE"
    elif perp_dist > half_width:
        return "AFTER"
    else:
        return "IN_ZONE"


def find_anchor_region(regions: list[Region], fold_markers: list) -> Optional[Region]:
    """
    Find an anchor region that is BEFORE all folds.

    If no such region exists, return the region affected by fewest folds.

    Args:
        regions: List of Region objects
        fold_markers: List of FoldMarker objects

    Returns:
        The anchor region, or None if no regions exist.
    """
    if not regions:
        return None

    if not fold_markers:
        return regions[0]

    # Find region that is BEFORE all folds
    for region in regions:
        point = region.representative_point
        all_before = True
        for fold in fold_markers:
            if classify_point_vs_fold(point, fold) != "BEFORE":
                all_before = False
                break
        if all_before:
            return region

    # No region is before all folds - find one with fewest affecting folds
    best_region = regions[0]
    best_count = len(fold_markers) + 1

    for region in regions:
        point = region.representative_point
        count = 0
        for fold in fold_markers:
            if classify_point_vs_fold(point, fold) != "BEFORE":
                count += 1
        if count < best_count:
            best_count = count
            best_region = region

    return best_region


def region_in_fold_column(fold_marker, region: Region) -> bool:
    """
    Check if a region is in the "column" of a fold - the band of board
    that the fold affects, extending infinitely along the fold direction.

    This is a broader check than fold_reaches_region: it returns True for
    both IN_ZONE regions (touched by marker lines) AND AFTER regions
    (beyond the marker lines but in the same band).

    For a vertical fold (markers oriented vertically):
    - The column is defined by the X-range of the marker endpoints
    - A region is in the column if its bounding box X-range overlaps

    Args:
        fold_marker: FoldMarker with line_a_start, line_a_end, etc.
        region: Region to check

    Returns:
        True if the region is in the fold's column
    """
    # Get fold marker line endpoints
    marker_xs = [
        fold_marker.line_a_start[0], fold_marker.line_a_end[0],
        fold_marker.line_b_start[0], fold_marker.line_b_end[0]
    ]
    marker_ys = [
        fold_marker.line_a_start[1], fold_marker.line_a_end[1],
        fold_marker.line_b_start[1], fold_marker.line_b_end[1]
    ]

    # Get the marker bounding box
    marker_x_min, marker_x_max = min(marker_xs), max(marker_xs)
    marker_y_min, marker_y_max = min(marker_ys), max(marker_ys)

    # Get region bounding box
    region_xs = [p[0] for p in region.outline]
    region_ys = [p[1] for p in region.outline]
    region_x_min, region_x_max = min(region_xs), max(region_xs)
    region_y_min, region_y_max = min(region_ys), max(region_ys)

    # Determine fold orientation by which axis the marker lines span more.
    # If markers span more in X (horizontal lines), the fold affects a vertical
    # "column" defined by that X range.
    # If markers span more in Y (vertical lines), the fold affects a horizontal
    # "band" defined by that Y range.
    marker_x_span = marker_x_max - marker_x_min
    marker_y_span = marker_y_max - marker_y_min

    # Small tolerance for floating point
    eps = 0.1

    if marker_x_span > marker_y_span:
        # Markers are horizontal (span X direction) - fold is a horizontal crease
        # The fold's column is defined by its X range
        # Regions must overlap in X to be in the column
        return not (region_x_max < marker_x_min - eps or region_x_min > marker_x_max + eps)
    else:
        # Markers are vertical (span Y direction) - fold is a vertical crease
        # The fold's column is defined by its Y range
        # Regions must overlap in Y to be in the column
        return not (region_y_max < marker_y_min - eps or region_y_min > marker_y_max + eps)


def fold_reaches_region(fold_marker, region: Region) -> bool:
    """
    Check if a fold's marker lines actually touch a region.

    A fold reaches a region if:
    1. Any endpoint of the fold's marker lines is inside the region, OR
    2. Any of the fold's marker lines intersect any edge of the region

    This is the key check for H-shaped boards: a fold on one arm
    shouldn't affect regions on the other arm.

    Args:
        fold_marker: FoldMarker with line_a_start, line_a_end, etc.
        region: Region to check

    Returns:
        True if the fold physically touches the region
    """
    # Get fold marker line endpoints
    marker_points = [
        fold_marker.line_a_start,
        fold_marker.line_a_end,
        fold_marker.line_b_start,
        fold_marker.line_b_end
    ]

    # Check if any marker endpoint is inside the region
    for p in marker_points:
        if point_in_polygon(p, region.outline):
            return True

    # Check if marker lines intersect region edges
    marker_lines = [
        (fold_marker.line_a_start, fold_marker.line_a_end),
        (fold_marker.line_b_start, fold_marker.line_b_end)
    ]

    n = len(region.outline)
    for line_start, line_end in marker_lines:
        for i in range(n):
            edge_start = region.outline[i]
            edge_end = region.outline[(i + 1) % n]
            if segments_intersect(line_start, line_end, edge_start, edge_end):
                return True

    return False


def detect_crossed_folds(
    region_from: Region,
    region_to: Region,
    fold_markers: list,
    already_in_recipe_with_class: list,
    fold_extents: dict = None,
    reach_cache: dict = None
) -> list[tuple[object, str]]:
    """
    Detect which folds are crossed when moving from region_from to region_to.

    Uses finite fold segments: a fold is only considered crossed if its
    finite extent (where it intersects the board) actually crosses the
    boundary between the two regions.

    Entry Direction Detection:
    - Front entry (entered_from_back=False): crossing from BEFORE into IN_ZONE or AFTER
    - Back entry (entered_from_back=True): crossing from AFTER into IN_ZONE or BEFORE

    Back entry occurs in multi-fold configurations where BFS traversal reaches
    a fold from its "far side" (geometrically past the fold). The entry direction
    is tracked so the transformation can mirror appropriately.

    Args:
        region_from: Source region
        region_to: Destination region
        fold_markers: List of all FoldMarker objects
        already_in_recipe_with_class: List of (fold, classification, entered_from_back) tuples
        fold_extents: Dict mapping fold marker id to (p1, p2) extent on board

    Returns:
        List of (fold_marker, classification, entered_from_back) tuples for newly crossed folds.
    """
    crossed = []

    point_from = region_from.representative_point
    point_to = region_to.representative_point

    # Extract just the fold objects for presence checking
    already_in_recipe = [entry[0] for entry in already_in_recipe_with_class]

    for fold in fold_markers:
        # Check if fold is already in recipe using identity comparison
        already_present = any(f is fold for f in already_in_recipe)

        # FINITE FOLD CHECK: Skip folds that don't affect the destination region
        # BUT only apply this for NEW folds, not for folds already in recipe that
        # need to upgrade from IN_ZONE to AFTER.
        if not already_present and fold_extents is not None:
            fold_extent = fold_extents.get(id(fold))

            # If fold has no extent (doesn't intersect board), skip it entirely
            if fold_extent is None:
                continue

            # Check if the fold affects the destination region (cached for performance)
            if reach_cache is not None:
                if not reach_cache.get((id(fold), region_to.index), False):
                    continue
            else:
                if not fold_reaches_region(fold, region_to) and not region_in_fold_column(fold, region_to):
                    continue

        class_to = classify_point_vs_fold(point_to, fold)

        # For folds not yet in recipe: add when crossing into the fold
        # Recipe format: (fold, classification, entered_from_back)
        if not already_present:
            class_from = classify_point_vs_fold(point_from, fold)
            # Detect crossing from BEFORE into fold (normal entry)
            if class_from == "BEFORE" and class_to != "BEFORE":
                crossed.append((fold, class_to, False))  # entered_from_back = False
            # Also detect crossing from AFTER into fold (back entry)
            elif class_from == "AFTER" and class_to == "IN_ZONE":
                crossed.append((fold, "IN_ZONE", True))  # entered_from_back = True
            elif class_from == "AFTER" and class_to == "BEFORE":
                # Crossed entire fold from back - treat as AFTER
                crossed.append((fold, "AFTER", True))  # entered_from_back = True
        else:
            # For folds already in recipe: upgrade IN_ZONE to AFTER
            # Use the RECIPE classification (not point-based) to handle cases
            # where hole geometry causes regions to reconnect unexpectedly.
            current_class = None
            current_back = False
            for entry in already_in_recipe_with_class:
                f = entry[0]
                c = entry[1]
                back = entry[2] if len(entry) > 2 else False
                if f is fold:
                    current_class = c
                    current_back = back
                    break

            # Upgrade if currently IN_ZONE and destination is not IN_ZONE
            if current_class == "IN_ZONE" and class_to != "IN_ZONE":
                crossed.append((fold, "AFTER", current_back))  # preserve entry direction

    return crossed


def compute_fold_recipes(
    regions: list[Region],
    adjacency: dict[int, list[int]],
    fold_markers: list,
    board_outline: Polygon = None
) -> None:
    """
    Compute fold_recipe for each region using BFS from anchor.

    Uses finite fold segments: a fold only affects regions that its
    extent (where it intersects the board) actually reaches.

    Modifies regions in-place to set their fold_recipe field.

    Args:
        regions: List of Region objects
        adjacency: Adjacency dict from build_region_adjacency()
        fold_markers: List of FoldMarker objects
        board_outline: Board outline polygon for computing fold extents
    """
    if not regions:
        return

    # Create index lookup
    region_by_index = {r.index: r for r in regions}

    # Compute fold extents (where each fold intersects the board outline)
    fold_extents = {}
    if board_outline is not None:
        for fold in fold_markers:
            extent = compute_fold_extent_on_board(fold, board_outline)
            if extent is not None:
                fold_extents[id(fold)] = extent

    # Precompute fold-region reachability to avoid redundant O(n) checks during BFS
    reach_cache = {}
    for region in regions:
        for fold in fold_markers:
            key = (id(fold), region.index)
            reach_cache[key] = fold_reaches_region(fold, region) or region_in_fold_column(fold, region)

    # Find anchor region
    anchor = find_anchor_region(regions, fold_markers)
    if anchor is None:
        return

    # BFS from anchor
    from collections import deque
    queue = deque([anchor])
    visited = {anchor.index}
    anchor.fold_recipe = []

    while queue:
        current = queue.popleft()

        for neighbor_idx in adjacency.get(current.index, []):
            if neighbor_idx in visited:
                continue

            neighbor = region_by_index[neighbor_idx]

            # Detect newly crossed folds (using finite fold segments)
            # Pass full recipe with classifications for proper IN_ZONE → AFTER upgrade
            crossed = detect_crossed_folds(
                current, neighbor, fold_markers, current.fold_recipe, fold_extents,
                reach_cache=reach_cache
            )

            # Neighbor's recipe inherits ALL folds from current.
            # Once you've crossed a fold, it stays in your recipe - you don't
            # "uncross" it by moving sideways to a different column.
            neighbor.fold_recipe = list(current.fold_recipe)

            # Add crossed folds, handling upgrades from IN_ZONE to AFTER
            # Recipe format: (fold, classification, entered_from_back)
            for fold, classification, entered_from_back in crossed:
                # Check if this fold is already in recipe (as IN_ZONE)
                existing_idx = None
                for i, entry in enumerate(neighbor.fold_recipe):
                    f = entry[0]
                    if f is fold:
                        existing_idx = i
                        break

                if existing_idx is not None:
                    # Upgrade classification if needed, preserve entry direction
                    if classification == "AFTER":
                        old_entry = neighbor.fold_recipe[existing_idx]
                        old_back = old_entry[2] if len(old_entry) > 2 else False
                        neighbor.fold_recipe[existing_idx] = (fold, "AFTER", old_back)
                else:
                    neighbor.fold_recipe.append((fold, classification, entered_from_back))

            visited.add(neighbor_idx)
            queue.append(neighbor)

    # Handle any disconnected regions (shouldn't happen normally)
    for region in regions:
        if region.index not in visited:
            # Classify directly based on representative point
            # But only for folds that actually intersect the board
            region.fold_recipe = []
            for fold in fold_markers:
                # Skip folds that don't intersect the board
                if fold_extents and id(fold) not in fold_extents:
                    continue

                classification = classify_point_vs_fold(
                    region.representative_point, fold
                )
                if classification != "BEFORE":
                    # For disconnected regions, assume normal entry (not from back)
                    region.fold_recipe.append((fold, classification, False))
