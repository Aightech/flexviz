"""Finds the arcs of the board outline again on the edges of each region."""

import math
from dataclasses import dataclass


@dataclass
class TaggedEdge:
    """An edge that knows whether it's a line or arc segment."""
    type: str          # "line" or "arc"
    start: tuple       # (x, y) 2D
    end: tuple         # (x, y) 2D
    center: tuple = None  # (x, y) for arcs
    radius: float = 0.0
    ccw: bool = True       # True = CCW arc from start to end


def _point_on_arc(pt, arc_segment, tolerance=0.01):
    """
    Check if a 2D point lies on an OutlineSegment arc.

    Verifies:
    1. Distance from point to arc center matches radius (within tolerance)
    2. Point's angle is within the arc's angular span (using mid point for sweep direction)

    The tolerance is automatically increased for points that may have been
    created by chord-based subdivision (fold zone cutting).  The maximum
    sagitta for a chord of length L on a circle of radius R is
    R - sqrt(R² - (L/2)²).  We use 15% of the radius as the upper bound.
    """
    if arc_segment.type != "arc" or arc_segment.center is None:
        return False

    cx, cy = arc_segment.center
    dx = pt[0] - cx
    dy = pt[1] - cy
    dist = math.sqrt(dx * dx + dy * dy)

    # Adaptive tolerance: allow up to 15% of radius for chord-displaced points
    effective_tol = max(tolerance, arc_segment.radius * 0.15)
    if abs(dist - arc_segment.radius) > effective_tol:
        return False

    # Check angular span using start, mid, end points
    angle_pt = math.atan2(dy, dx)
    angle_start = math.atan2(arc_segment.start[1] - cy, arc_segment.start[0] - cx)
    angle_end = math.atan2(arc_segment.end[1] - cy, arc_segment.end[0] - cx)

    if arc_segment.mid is not None:
        angle_mid = math.atan2(arc_segment.mid[1] - cy, arc_segment.mid[0] - cx)
    else:
        # Without mid, assume short arc from start to end CCW
        angle_mid = (angle_start + angle_end) / 2

    # Determine sweep direction from start -> mid -> end
    # Normalize all angles to [0, 2*pi)
    def norm_angle(a):
        return a % (2 * math.pi)

    a_s = norm_angle(angle_start)
    a_m = norm_angle(angle_mid)
    a_e = norm_angle(angle_end)
    a_p = norm_angle(angle_pt)

    # Check if mid is in the CCW sweep from start to end
    def in_ccw_sweep(start, end, test):
        """Check if test angle is in CCW sweep from start to end."""
        if start <= end:
            return start <= test <= end
        else:  # wraps around 2*pi
            return test >= start or test <= end

    # Determine if the arc goes CCW or CW by checking mid
    if in_ccw_sweep(a_s, a_e, a_m):
        # CCW from start to end
        return in_ccw_sweep(a_s, a_e, a_p)
    else:
        # CW from start to end = CCW from end to start
        return in_ccw_sweep(a_e, a_s, a_p)


def _arc_segment_is_ccw(arc_segment):
    """True when an original arc segment sweeps counter-clockwise.

    Derived from the segment's own start/mid/end: for a CCW arc the CCW
    deltas start->mid and mid->end add up to the arc's sweep (< 2pi); for
    a CW arc they add up to 4pi minus that sweep (> 2pi).
    """
    if arc_segment.mid is None:
        return True
    cx, cy = arc_segment.center

    def _ang(p):
        return math.atan2(p[1] - cy, p[0] - cx)

    def _ccw_delta(a, b):
        d = b - a
        while d <= 0:
            d += 2 * math.pi
        return d

    a_s, a_m, a_e = (_ang(arc_segment.start), _ang(arc_segment.mid),
                     _ang(arc_segment.end))
    return _ccw_delta(a_s, a_m) + _ccw_delta(a_m, a_e) <= 2 * math.pi + 1e-9


def _arc_param_on_segment(pt, arc_segment, parent_ccw):
    """Angular position of *pt* along an arc, measured from the arc's start
    in the arc's own sweep direction (0 .. 2pi)."""
    cx, cy = arc_segment.center
    d = (math.atan2(pt[1] - cy, pt[0] - cx) -
         math.atan2(arc_segment.start[1] - cy, arc_segment.start[0] - cx))
    if not parent_ccw:
        d = -d
    return d % (2 * math.pi)


def _recover_arcs(region_outline, original_segments, tolerance=0.01):
    """
    Recover arc info for edges in a region outline after planar subdivision.

    For each consecutive edge (v[i] -> v[i+1]), check if both endpoints lie on
    the same original arc segment. If yes, tag as arc with parent's center/radius.

    Args:
        region_outline: list of (x, y) vertices from subdivision
        original_segments: list of OutlineSegment from the original board outline

    Returns:
        list of TaggedEdge
    """
    n = len(region_outline)
    tagged = []

    # Filter to just arc segments for efficiency
    arc_segments = [s for s in original_segments if s.type == "arc" and s.center is not None]

    for i in range(n):
        p1 = region_outline[i]
        p2 = region_outline[(i + 1) % n]

        # Check if this edge lies on any original arc
        matched_arc = None
        for arc in arc_segments:
            if _point_on_arc(p1, arc, tolerance) and _point_on_arc(p2, arc, tolerance):
                matched_arc = arc
                break

        if matched_arc is not None:
            # Sweep direction comes from the parent arc, not from a
            # midpoint test: on an arc wider than 180 degrees the CCW
            # midpoint of a chord can land inside the arc's own angular
            # span, which flips the flag on some chords and stops
            # _merge_consecutive_arcs from rejoining them.
            parent_ccw = _arc_segment_is_ccw(matched_arc)
            t1 = _arc_param_on_segment(p1, matched_arc, parent_ccw)
            t2 = _arc_param_on_segment(p2, matched_arc, parent_ccw)
            # Region outlines may traverse the arc against its own
            # direction; chords are short, so a forward step stays < pi.
            forward = ((t2 - t1) % (2 * math.pi)) <= math.pi
            ccw = parent_ccw if forward else (not parent_ccw)
            tagged.append(TaggedEdge(
                type="arc",
                start=p1,
                end=p2,
                center=matched_arc.center,
                radius=matched_arc.radius,
                ccw=ccw,
            ))
        else:
            tagged.append(TaggedEdge(
                type="line",
                start=p1,
                end=p2,
            ))

    # Merge consecutive arcs on the same circle into single arcs
    merged = _merge_consecutive_arcs(tagged, tolerance)
    return merged


def _merge_consecutive_arcs(tagged, tolerance=0.01):
    """Merge consecutive TaggedEdges that are arcs on the same circle.

    Adjacent arcs with matching center and radius are combined into a single
    arc edge spanning from the first arc's start to the last arc's end.
    """
    if not tagged:
        return tagged

    merged = []
    i = 0
    while i < len(tagged):
        e = tagged[i]
        if e.type != 'arc':
            merged.append(e)
            i += 1
            continue

        # Start a run of arcs on the same circle
        run_start = e.start
        run_end = e.end
        cx, cy, r = e.center[0], e.center[1], e.radius
        ccw = e.ccw
        j = i + 1
        while j < len(tagged):
            nxt = tagged[j]
            if (nxt.type == 'arc' and
                    abs(nxt.center[0] - cx) < tolerance and
                    abs(nxt.center[1] - cy) < tolerance and
                    abs(nxt.radius - r) < tolerance and
                    nxt.ccw == ccw):
                run_end = nxt.end
                j += 1
            else:
                break

        merged.append(TaggedEdge(
            type='arc',
            start=run_start,
            end=run_end,
            center=e.center,
            radius=e.radius,
            ccw=ccw,
        ))
        i = j

    return merged


def _recover_circle_holes(region_holes, circle_cutouts, drill_holes, tolerance=0.01):
    """
    Identify which region holes are actually circles (from cutouts or drill holes).

    For each hole polygon, check if all vertices are equidistant from a known circle
    center. If so, return it as a circle descriptor instead of a polygon.

    Args:
        region_holes: list of hole vertex lists from subdivision
        circle_cutouts: list of CircleCutout objects (center_x, center_y, radius)
        drill_holes: list of DrillHole objects (center_x, center_y, diameter)

    Returns:
        list of ('circle', (cx, cy), radius) or ('polygon', [TaggedEdge...])
    """
    # Build list of known circles: (cx, cy, radius)
    known_circles = []
    if circle_cutouts:
        for c in circle_cutouts:
            known_circles.append((c.center_x, c.center_y, c.radius))
    if drill_holes:
        for h in drill_holes:
            known_circles.append((h.center_x, h.center_y, h.diameter / 2))

    result = []
    for hole in region_holes:
        if len(hole) < 3:
            result.append(('polygon', [TaggedEdge(type="line", start=hole[i], end=hole[(i+1) % len(hole)]) for i in range(len(hole))]))
            continue

        matched = False
        for (cx, cy, r) in known_circles:
            all_match = True
            for v in hole:
                dx = v[0] - cx
                dy = v[1] - cy
                dist = math.sqrt(dx * dx + dy * dy)
                if abs(dist - r) > tolerance:
                    all_match = False
                    break
            if all_match:
                result.append(('circle', (cx, cy), r))
                matched = True
                break

        if not matched:
            # Return as polygon with line edges
            n = len(hole)
            edges = [TaggedEdge(type="line", start=hole[i], end=hole[(i+1) % n]) for i in range(n)]
            result.append(('polygon', edges))

    return result


def _sample_arc_2d(start, end, center, radius, ccw, n_samples=32):
    """Sample a 2D arc at n_samples evenly-spaced points.

    Returns list of (x, y) points from start to end, inclusive.
    """
    cx, cy = center
    a_start = math.atan2(start[1] - cy, start[0] - cx)
    a_end = math.atan2(end[1] - cy, end[0] - cx)

    if ccw:
        sweep = a_end - a_start
        if sweep <= 0:
            sweep += 2 * math.pi
    else:
        sweep = a_end - a_start
        if sweep >= 0:
            sweep -= 2 * math.pi

    points = []
    for i in range(n_samples):
        t = i / (n_samples - 1) if n_samples > 1 else 0.0
        angle = a_start + t * sweep
        points.append((cx + radius * math.cos(angle),
                        cy + radius * math.sin(angle)))
    return points
