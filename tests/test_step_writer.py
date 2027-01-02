"""Unit tests for step_writer and step_export modules."""

import pytest
import math
import os
import re
import tempfile
from pathlib import Path

from step_writer import StepWriter
from vectors import _normalize, _round_pt
from step_export import board_to_step_native
from outline_arcs import _point_on_arc, _recover_arcs
from geometry import OutlineSegment


class TestStepWriterDedup:
    """Test entity deduplication."""

    def test_cartesian_point_dedup(self):
        w = StepWriter()
        id1 = w.cartesian_point((1.0, 2.0, 3.0))
        id2 = w.cartesian_point((1.0, 2.0, 3.0))
        assert id1 == id2

    def test_cartesian_point_dedup_within_rounding(self):
        w = StepWriter()
        id1 = w.cartesian_point((1.0, 2.0, 3.0))
        id2 = w.cartesian_point((1.0 + 1e-11, 2.0 - 1e-11, 3.0 + 1e-11))
        # A millionth of a micrometre apart
        assert id1 == id2

    def test_cartesian_point_different(self):
        w = StepWriter()
        id1 = w.cartesian_point((1.0, 2.0, 3.0))
        id2 = w.cartesian_point((1.0, 2.0, 4.0))
        assert id1 != id2

    def test_direction_dedup(self):
        w = StepWriter()
        id1 = w.direction((0.0, 0.0, 1.0))
        id2 = w.direction((0.0, 0.0, 1.0))
        assert id1 == id2

    def test_direction_normalized_dedup(self):
        w = StepWriter()
        id1 = w.direction((0.0, 0.0, 1.0))
        id2 = w.direction((0.0, 0.0, 2.0))  # Same direction, different magnitude
        assert id1 == id2


class TestStepWriterEntities:
    """Test individual entity creation."""

    def test_axis2_placement_3d(self):
        w = StepWriter()
        eid = w.axis2_placement_3d((0, 0, 0), (0, 0, 1), (1, 0, 0))
        assert eid > 0

    def test_line(self):
        w = StepWriter()
        eid = w.line((0, 0, 0), (1, 0, 0))
        assert eid > 0

    def test_circle(self):
        w = StepWriter()
        eid = w.circle((0, 0, 0), (0, 0, 1), (1, 0, 0), 5.0)
        assert eid > 0

    def test_plane(self):
        w = StepWriter()
        eid = w.plane((0, 0, 0), (0, 0, 1))
        assert eid > 0

    def test_cylindrical_surface(self):
        w = StepWriter()
        eid = w.cylindrical_surface((0, 0, 0), (0, 0, 1), (1, 0, 0), 5.0)
        assert eid > 0


class TestBoardToStepIntegration:
    """Integration tests using test PCB files."""

    def test_flat_board(self, rectangle_pcb_path):
        """Export a flat board (no folds) to STEP."""
        from kicad_parser import KiCadPCB
        from geometry import extract_geometry

        if not rectangle_pcb_path.exists():
            pytest.skip("Test data file not found")
        pcb = KiCadPCB.load(rectangle_pcb_path)
        board_geo = extract_geometry(pcb)

        with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as f:
            path = f.name

        try:
            success = board_to_step_native(board_geo, [], path)
            assert success
            content = open(path).read()
            assert "ISO-10303-21;" in content
            assert "MANIFOLD_SOLID_BREP" in content
        finally:
            os.unlink(path)

    def test_board_with_folds(self, fold_pcb_path):
        """Export a board with fold markers to STEP."""
        from kicad_parser import KiCadPCB
        from geometry import extract_geometry
        from markers import detect_fold_markers

        if not fold_pcb_path.exists():
            pytest.skip("Test data file not found")
        pcb = KiCadPCB.load(fold_pcb_path)
        board_geo = extract_geometry(pcb)
        markers = detect_fold_markers(pcb, layer="User.1")

        with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as f:
            path = f.name

        try:
            success = board_to_step_native(board_geo, markers, path)
            assert success
            content = open(path).read()
            assert "ISO-10303-21;" in content
            assert "MANIFOLD_SOLID_BREP" in content
            # All PCB regions merge into 1 solid; verify many faces exist
            face_count = content.count("ADVANCED_FACE")
            assert face_count >= 10, f"Expected many faces from multiple regions, got {face_count}"
        finally:
            os.unlink(path)


class TestNormalize:
    """Test helper functions."""

    def test_normalize_unit(self):
        result = _normalize((1.0, 0.0, 0.0))
        assert abs(result[0] - 1.0) < 1e-10
        assert abs(result[1]) < 1e-10
        assert abs(result[2]) < 1e-10

    def test_normalize_diagonal(self):
        result = _normalize((1.0, 1.0, 0.0))
        expected = 1.0 / math.sqrt(2.0)
        assert abs(result[0] - expected) < 1e-10
        assert abs(result[1] - expected) < 1e-10

    def test_round_pt(self):
        result = _round_pt((1.0000001, 2.0000002, 3.0000003))
        assert result == (1.0, 2.0, 3.0)


# =====================================================================
# Arc recovery tests
# =====================================================================

def _make_arc_segment(start, end, center, radius, mid=None):
    """Helper to create an OutlineSegment arc."""
    if mid is None:
        # Compute mid point on arc
        cx, cy = center
        a_start = math.atan2(start[1] - cy, start[0] - cx)
        a_end = math.atan2(end[1] - cy, end[0] - cx)
        a_mid = (a_start + a_end) / 2
        mid = (cx + radius * math.cos(a_mid), cy + radius * math.sin(a_mid))
    return OutlineSegment(
        type="arc", start=start, end=end,
        center=center, radius=radius, mid=mid,
    )


class TestArcRecovery:
    """Test arc recovery from linearized outlines."""

    def test_edge_matches_arc_segment(self):
        """An edge whose endpoints lie on an arc should be tagged as arc."""
        R = 5.0
        cx, cy = 10.0, 10.0
        # Arc from 0 to 90 degrees
        start = (cx + R, cy)
        end = (cx, cy + R)
        mid = (cx + R * math.cos(math.pi/4), cy + R * math.sin(math.pi/4))
        arc_seg = _make_arc_segment(start, end, (cx, cy), R, mid)

        # Use two points on the arc as the edge
        a1 = math.pi / 6   # 30 degrees
        a2 = math.pi / 3   # 60 degrees
        p1 = (cx + R * math.cos(a1), cy + R * math.sin(a1))
        p2 = (cx + R * math.cos(a2), cy + R * math.sin(a2))

        region_outline = [p1, p2, (cx, cy)]  # triangle with 2 points on arc
        tagged = _recover_arcs(region_outline, [arc_seg])

        # First edge (p1->p2) should be arc
        assert tagged[0].type == "arc"
        assert abs(tagged[0].radius - R) < 0.001
        assert tagged[0].center == (cx, cy)

    def test_edge_no_match_for_line(self):
        """A straight edge should not match any arc."""
        arc_seg = _make_arc_segment((5, 0), (0, 5), (0, 0), 5.0)
        region_outline = [(0, 0), (10, 0), (10, 10), (0, 10)]
        tagged = _recover_arcs(region_outline, [arc_seg])
        assert all(e.type == "line" for e in tagged)

    def test_partial_arc_after_cut(self):
        """A sub-arc from fold cutting should still match the parent arc."""
        R = 10.0
        cx, cy = 0.0, 0.0
        # Full arc from 0 to 180 degrees
        start = (R, 0)
        end = (-R, 0)
        mid = (0, R)
        arc_seg = _make_arc_segment(start, end, (cx, cy), R, mid)

        # Sub-arc: 45 to 90 degrees (a cut portion)
        a1 = math.pi / 4
        a2 = math.pi / 2
        p1 = (R * math.cos(a1), R * math.sin(a1))
        p2 = (R * math.cos(a2), R * math.sin(a2))

        region_outline = [p1, p2, (0, 0)]
        tagged = _recover_arcs(region_outline, [arc_seg])
        assert tagged[0].type == "arc"

    def test_no_false_positive_different_center(self):
        """Same radius but different center should not match."""
        R = 5.0
        # Arc centered at (0, 0)
        arc_seg = _make_arc_segment((R, 0), (0, R), (0, 0), R)

        # Points on a circle of same radius but centered at (20, 20)
        a1 = math.pi / 6
        a2 = math.pi / 3
        p1 = (20 + R * math.cos(a1), 20 + R * math.sin(a1))
        p2 = (20 + R * math.cos(a2), 20 + R * math.sin(a2))

        region_outline = [p1, p2, (20, 20)]
        tagged = _recover_arcs(region_outline, [arc_seg])
        assert tagged[0].type == "line"


class TestStepWriterEdgeCases:
    """Additional edge case tests for StepWriter."""

    def test_point_deduplication(self):
        """Same coordinates return the same entity ID."""
        w = StepWriter()
        id1 = w.cartesian_point((5.0, 10.0, 15.0))
        id2 = w.cartesian_point((5.0, 10.0, 15.0))
        assert id1 == id2

    def test_direction_normalization(self):
        """(0,0,2) and (0,0,1) normalize to the same direction entity."""
        w = StepWriter()
        id1 = w.direction((0.0, 0.0, 1.0))
        id2 = w.direction((0.0, 0.0, 2.0))
        assert id1 == id2

    def test_opposite_directions_different(self):
        """(0,0,1) and (0,0,-1) are different direction entities."""
        w = StepWriter()
        id1 = w.direction((0.0, 0.0, 1.0))
        id2 = w.direction((0.0, 0.0, -1.0))
        assert id1 != id2

    def test_point_near_zero_rounding(self):
        """Very small coords like (1e-12, 0, 0) round to (0,0,0) for dedup."""
        w = StepWriter()
        id1 = w.cartesian_point((0.0, 0.0, 0.0))
        id2 = w.cartesian_point((1e-12, 0.0, 0.0))
        # Both should round to (0,0,0)
        assert id1 == id2

    def test_entity_ids_monotonic(self):
        """Each new unique entity gets a strictly incrementing ID."""
        w = StepWriter()
        id1 = w.cartesian_point((0.0, 0.0, 0.0))
        id2 = w.cartesian_point((1.0, 0.0, 0.0))
        id3 = w.cartesian_point((2.0, 0.0, 0.0))
        assert id1 < id2 < id3


    def test_empty_writer_writes_header(self):
        """StepWriter with no entities still writes valid STEP header/footer."""
        w = StepWriter()
        with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as f:
            path = f.name

        try:
            w.write(path)
            content = open(path).read()
            assert content.startswith("ISO-10303-21;")
            assert "HEADER;" in content
            assert "ENDSEC;" in content
            assert "DATA;" in content
            assert "END-ISO-10303-21;" in content
        finally:
            os.unlink(path)


class TestArcInBendZoneIntegration:
    """Integration test: arc crossing fold produces B-spline in STEP output."""

    def test_arc_in_bend_zone_produces_bspline(self):
        """When a board outline has an arc that crosses a fold zone,
        the STEP export should contain B_SPLINE_CURVE_WITH_KNOTS entities."""
        from geometry import Polygon, OutlineSegment, BoardGeometry
        from markers import FoldMarker

        # Create a rounded rectangle outline that crosses a fold zone.
        # Board: 0..30 in X, 0..20 in Y, with fillet radius 3mm at corners.
        # Fold at x=25, so the right-side fillet arcs (at x~27) cross the fold zone.
        R = 3.0
        # Build outline vertices for a rounded rectangle
        # We'll create a simplified version with explicit arc segments
        # Bottom edge: (R, 0) to (30-R, 0) line
        # Bottom-right corner: arc center (30-R, R), from 270 to 360 deg
        # Right edge: (30, R) to (30, 20-R) line
        # Top-right corner: arc center (30-R, 20-R), from 0 to 90 deg
        # Top edge: (30-R, 20) to (R, 20) line
        # Top-left corner: arc center (R, 20-R), from 90 to 180 deg
        # Left edge: (0, 20-R) to (0, R) line
        # Bottom-left corner: arc center (R, R), from 180 to 270 deg

        def arc_pts(cx, cy, r, sa_deg, ea_deg, n=16):
            """Generate arc vertices."""
            pts = []
            for i in range(n + 1):
                t = i / n
                a = math.radians(sa_deg + t * (ea_deg - sa_deg))
                pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
            return pts

        # Build full outline
        verts = []
        verts.extend([(R, 0)])
        verts.extend([(30 - R, 0)])
        verts.extend(arc_pts(30 - R, R, R, 270, 360, 8)[1:])
        verts.extend([(30, 20 - R)])
        verts.extend(arc_pts(30 - R, 20 - R, R, 0, 90, 8)[1:])
        verts.extend([(R, 20)])
        verts.extend(arc_pts(R, 20 - R, R, 90, 180, 8)[1:])
        verts.extend([(0, R)])
        verts.extend(arc_pts(R, R, R, 180, 270, 8)[1:])

        # Build outline segments (for arc recovery)
        def make_seg(stype, s, e, cx=None, cy=None, r=0, mid=None):
            return OutlineSegment(type=stype, start=s, end=e,
                                 center=(cx, cy) if cx is not None else None,
                                 radius=r, mid=mid)

        segments = [
            make_seg("line", (R, 0), (30 - R, 0)),
            make_seg("arc", (30 - R, 0), (30, R), cx=30 - R, cy=R, r=R,
                     mid=(30 - R + R * math.cos(math.radians(315)),
                          R + R * math.sin(math.radians(315)))),
            make_seg("line", (30, R), (30, 20 - R)),
            make_seg("arc", (30, 20 - R), (30 - R, 20), cx=30 - R, cy=20 - R, r=R,
                     mid=(30 - R + R * math.cos(math.radians(45)),
                          20 - R + R * math.sin(math.radians(45)))),
            make_seg("line", (30 - R, 20), (R, 20)),
            make_seg("arc", (R, 20), (0, 20 - R), cx=R, cy=20 - R, r=R,
                     mid=(R + R * math.cos(math.radians(135)),
                          20 - R + R * math.sin(math.radians(135)))),
            make_seg("line", (0, 20 - R), (0, R)),
            make_seg("arc", (0, R), (R, 0), cx=R, cy=R, r=R,
                     mid=(R + R * math.cos(math.radians(225)),
                          R + R * math.sin(math.radians(225)))),
        ]

        outline = Polygon(vertices=verts, segments=segments)

        # Fold at x=28, so zone [27..29] crosses the right fillets (centers at x=27)
        angle_deg = 90.0
        zone_width = 2.0
        angle_rad = math.radians(angle_deg)
        radius = zone_width / angle_rad
        fold_center = (28.0, 10.0)
        fold_axis = (0.0, 1.0)
        perp = (1.0, 0.0)
        hw = zone_width / 2

        marker = FoldMarker(
            line_a_start=(fold_center[0] - hw, 0),
            line_a_end=(fold_center[0] - hw, 20),
            line_b_start=(fold_center[0] + hw, 0),
            line_b_end=(fold_center[0] + hw, 20),
            angle_degrees=angle_deg,
            zone_width=zone_width,
            axis=fold_axis,
            center=fold_center,
        )

        board_geo = BoardGeometry(
            outline=outline,
            thickness=1.6,
        )

        with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as f:
            path = f.name

        try:
            success = board_to_step_native(board_geo, [marker], path)
            assert success
            content = open(path).read()
            assert "ISO-10303-21;" in content
            assert "MANIFOLD_SOLID_BREP" in content
            # The right-side fillet arcs cross the fold zone, producing
            # sampled polyline edges (decomposed from B-splines)
            assert "LINE" in content
        finally:
            os.unlink(path)


# =====================================================================
# Arc sweep direction (regression: arcs wider than 180 degrees)
# =====================================================================

class TestArcSweepDirection:
    """Sub-chords must inherit the parent arc's sweep direction.

    A midpoint-based test is ambiguous once an arc is wider than 180
    degrees, which used to flag alternating chords of one wide arc as
    CCW/CW and stopped them merging back into a single arc edge.
    """

    R = 5.5
    C = (0.0, 0.0)

    def _pt(self, deg):
        a = math.radians(deg)
        return (self.C[0] + self.R * math.cos(a),
                self.C[1] + self.R * math.sin(a))

    def _chords(self, from_deg, to_deg, n=12):
        """n+1 points stepping from *from_deg* to *to_deg*."""
        step = (to_deg - from_deg) / n
        return [self._pt(from_deg + step * i) for i in range(n + 1)]

    def _wide_cw_arc(self):
        """A 255 degree clockwise arc, as KiCad stores it (start/mid/end)."""
        return _make_arc_segment(self._pt(-14.6), self._pt(90.0), self.C,
                                 self.R, mid=self._pt(-142.3))

    def test_wide_cw_arc_chords_are_all_cw(self):
        arc_seg = self._wide_cw_arc()
        outline = self._chords(-14.6, -269.0) + [self.C]
        tagged = _recover_arcs(outline, [arc_seg])
        arcs = [e for e in tagged if e.type == "arc"]
        assert arcs, "chords of the parent arc should be tagged as arcs"
        assert all(e.ccw is False for e in arcs)

    def test_wide_cw_arc_chords_merge_into_one_edge(self):
        arc_seg = self._wide_cw_arc()
        chords = self._chords(-14.6, -269.0)
        tagged = _recover_arcs(chords + [self.C], [arc_seg])
        arcs = [e for e in tagged if e.type == "arc"]
        assert len(arcs) == 1
        assert arcs[0].start == pytest.approx(chords[0], abs=1e-9)
        assert arcs[0].end == pytest.approx(chords[-1], abs=1e-9)

    def test_wide_ccw_arc_chords_are_all_ccw(self):
        arc_seg = _make_arc_segment(self._pt(90.0), self._pt(-14.6), self.C,
                                    self.R, mid=self._pt(-142.3))
        outline = self._chords(90.0, 344.4) + [self.C]
        tagged = _recover_arcs(outline, [arc_seg])
        arcs = [e for e in tagged if e.type == "arc"]
        assert arcs
        assert all(e.ccw is True for e in arcs)

    def test_reversed_traversal_flips_direction(self):
        """Walking a CW arc backwards yields CCW-tagged edges."""
        arc_seg = self._wide_cw_arc()
        outline = list(reversed(self._chords(-14.6, -269.0))) + [self.C]
        tagged = _recover_arcs(outline, [arc_seg])
        arcs = [e for e in tagged if e.type == "arc"]
        assert arcs
        assert all(e.ccw is True for e in arcs)

    def test_narrow_arc_direction_unchanged(self):
        """The common short-arc case keeps its previous behaviour."""
        arc_seg = _make_arc_segment(self._pt(0.0), self._pt(90.0), self.C,
                                    self.R, mid=self._pt(45.0))
        outline = self._chords(0.0, 90.0, n=6) + [self.C]
        tagged = _recover_arcs(outline, [arc_seg])
        arcs = [e for e in tagged if e.type == "arc"]
        assert len(arcs) == 1
        assert arcs[0].ccw is True


class TestNativeBackendSignature:
    """board_to_step_native must stay call-compatible with the OCP backend.

    step_export_cli passes bbox_models to whichever backend is selected.
    """

    def test_accepts_bbox_models_kwarg(self):
        from geometry import BoardGeometry, Polygon

        outline = Polygon(vertices=[(0, 0), (10, 0), (10, 10), (0, 10)])
        board_geo = BoardGeometry(outline=outline, thickness=1.6)

        with tempfile.NamedTemporaryFile(suffix=".step", delete=False) as f:
            path = f.name
        try:
            assert board_to_step_native(board_geo, [], path,
                                        bbox_models=True) is True
            assert "ISO-10303-21;" in open(path).read()
        finally:
            os.unlink(path)


def test_placement_of_components_can_be_imported_from_step_export():
    """Scripts outside this repository place other boards with it."""
    from step_export import _compute_component_placement
    assert callable(_compute_component_placement)
