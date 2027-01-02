"""Unit tests for markers module."""

import pytest
import math
from pathlib import Path

from kicad_parser import KiCadPCB, GraphicLine, Dimension
from markers import (
    FoldMarker,
    find_dotted_lines,
    find_line_pairs,
    associate_dimensions,
    create_fold_marker,
    detect_fold_markers,
    _line_angle,
    _line_midpoint,
    _line_length,
    _distance_point_to_line,
    _lines_parallel,
    _distance_between_parallel_lines,
    _parse_angle_from_text,
    _scan_variable_assignments,
    angle_from_names,
    named_angles,
    named_angles_after_refresh,
    names_in,
)


class TestHelperFunctions:
    """Tests for helper functions."""

    def test_line_angle_horizontal(self):
        """Test angle of horizontal line."""
        line = GraphicLine(0, 0, 10, 0, "User.1")
        angle = _line_angle(line)
        assert abs(angle) < 0.01  # ~0 radians

    def test_line_angle_vertical(self):
        """Test angle of vertical line."""
        line = GraphicLine(0, 0, 0, 10, "User.1")
        angle = _line_angle(line)
        assert abs(angle - math.pi / 2) < 0.01  # ~90 degrees

    def test_line_angle_diagonal(self):
        """Test angle of 45-degree line."""
        line = GraphicLine(0, 0, 10, 10, "User.1")
        angle = _line_angle(line)
        assert abs(angle - math.pi / 4) < 0.01  # ~45 degrees

    def test_line_midpoint(self):
        """Test midpoint calculation."""
        line = GraphicLine(0, 0, 10, 20, "User.1")
        mid = _line_midpoint(line)
        assert mid == (5, 10)

    def test_line_length(self):
        """Test length calculation."""
        line = GraphicLine(0, 0, 3, 4, "User.1")
        length = _line_length(line)
        assert abs(length - 5.0) < 0.01  # 3-4-5 triangle

    def test_distance_point_to_line(self):
        """Test point-to-line distance."""
        line = GraphicLine(0, 0, 10, 0, "User.1")
        # Point directly above middle of line
        dist = _distance_point_to_line((5, 5), line)
        assert abs(dist - 5.0) < 0.01

    def test_distance_point_to_line_endpoint(self):
        """Test point-to-line distance near endpoint."""
        line = GraphicLine(0, 0, 10, 0, "User.1")
        # Point beyond end of line
        dist = _distance_point_to_line((15, 0), line)
        assert abs(dist - 5.0) < 0.01

    def test_lines_parallel_horizontal(self):
        """Test parallel detection for horizontal lines."""
        line1 = GraphicLine(0, 0, 10, 0, "User.1")
        line2 = GraphicLine(0, 5, 10, 5, "User.1")
        assert _lines_parallel(line1, line2)

    def test_lines_parallel_vertical(self):
        """Test parallel detection for vertical lines."""
        line1 = GraphicLine(0, 0, 0, 10, "User.1")
        line2 = GraphicLine(5, 0, 5, 10, "User.1")
        assert _lines_parallel(line1, line2)

    def test_lines_not_parallel(self):
        """Test non-parallel lines."""
        line1 = GraphicLine(0, 0, 10, 0, "User.1")
        line2 = GraphicLine(0, 0, 10, 10, "User.1")
        assert not _lines_parallel(line1, line2)

    def test_lines_parallel_opposite_direction(self):
        """Test parallel lines drawn in opposite directions."""
        line1 = GraphicLine(0, 0, 10, 0, "User.1")
        line2 = GraphicLine(10, 5, 0, 5, "User.1")  # Reversed direction
        assert _lines_parallel(line1, line2)

    def test_distance_between_parallel_lines(self):
        """Test distance between parallel lines."""
        line1 = GraphicLine(0, 0, 10, 0, "User.1")
        line2 = GraphicLine(0, 5, 10, 5, "User.1")
        dist = _distance_between_parallel_lines(line1, line2)
        assert abs(dist - 5.0) < 0.01


class TestParseAngle:
    """Tests for angle parsing from text."""

    def test_parse_simple_integer(self):
        """Test parsing simple integer angle."""
        assert _parse_angle_from_text("90") == (90.0, "")

    def test_parse_with_degree_symbol(self):
        """Test parsing angle with degree symbol."""
        assert _parse_angle_from_text("90°") == (90.0, "")

    def test_parse_positive_sign(self):
        """Test parsing positive angle."""
        assert _parse_angle_from_text("+90°") == (90.0, "")

    def test_parse_negative_angle(self):
        """Test parsing negative angle."""
        assert _parse_angle_from_text("-45°") == (-45.0, "")

    def test_parse_decimal(self):
        """Test parsing decimal angle."""
        assert _parse_angle_from_text("45.5") == (45.5, "")

    def test_parse_with_deg_suffix(self):
        """Test parsing with 'deg' suffix."""
        assert _parse_angle_from_text("90 deg") == (90.0, "")

    def test_parse_empty(self):
        """Test parsing empty string."""
        assert _parse_angle_from_text("")[0] is None

    def test_parse_invalid(self):
        """Test parsing invalid text."""
        assert _parse_angle_from_text("not a number")[0] is None

    def test_parse_variable(self):
        """Test parsing variable reference."""
        val, label = _parse_angle_from_text("a", {"a": 90.0})
        assert val == 90.0
        assert label == "a"

    def test_parse_negated_variable(self):
        """Test parsing negated variable."""
        val, label = _parse_angle_from_text("-a", {"a": 45.0})
        assert val == -45.0
        assert label == "-a"

    def test_parse_expression(self):
        """Test parsing arithmetic expression."""
        val, label = _parse_angle_from_text("a + 10", {"a": 80.0})
        assert val == 90.0
        assert label == "a + 10"

    def test_parse_unassigned_variable_defaults_zero(self):
        """Test that unassigned variables default to 0."""
        val, label = _parse_angle_from_text("x", {})
        assert val == 0.0
        assert label == "x"

    def test_parse_numeric_with_variables_dict(self):
        """Test that numeric literals still work when variables are provided."""
        val, label = _parse_angle_from_text("90°", {"a": 45.0})
        assert val == 90.0
        assert label == ""


class TestScanVariables:
    """Tests for variable assignment scanning."""

    def test_simple_assignment(self):
        texts = [{'text': 'a=90', 'x': 0, 'y': 0}]
        assert _scan_variable_assignments(texts) == {'a': 90.0}

    def test_assignment_with_spaces(self):
        texts = [{'text': 'bend_angle = 45', 'x': 0, 'y': 0}]
        assert _scan_variable_assignments(texts) == {'bend_angle': 45.0}

    def test_negative_value(self):
        texts = [{'text': 'x = -30.5', 'x': 0, 'y': 0}]
        assert _scan_variable_assignments(texts) == {'x': -30.5}

    def test_with_degree_symbol(self):
        texts = [{'text': 'a = 90°', 'x': 0, 'y': 0}]
        assert _scan_variable_assignments(texts) == {'a': 90.0}

    def test_non_assignment_ignored(self):
        texts = [
            {'text': 'a=90', 'x': 0, 'y': 0},
            {'text': 'just text', 'x': 0, 'y': 0},
            {'text': '45°', 'x': 0, 'y': 0},
        ]
        assert _scan_variable_assignments(texts) == {'a': 90.0}

    def test_multiple_assignments(self):
        texts = [
            {'text': 'a=90', 'x': 0, 'y': 0},
            {'text': 'b = -45', 'x': 0, 'y': 0},
        ]
        result = _scan_variable_assignments(texts)
        assert result == {'a': 90.0, 'b': -45.0}


class TestFoldMarker:
    """Tests for FoldMarker dataclass."""

    def test_create_fold_marker(self):
        """Test creating fold marker."""
        line_a = GraphicLine(40, 0, 40, 30, "User.1")
        line_b = GraphicLine(45, 0, 45, 30, "User.1")

        marker = create_fold_marker(line_a, line_b, 90.0)

        assert marker.angle_degrees == 90.0
        assert abs(marker.zone_width - 5.0) < 0.01
        # radius = zone_width / angle_radians = 5 / (pi/2) ≈ 3.18
        assert abs(marker.radius - 5.0 / (math.pi / 2)) < 0.01

    def test_fold_marker_axis(self):
        """Test fold marker axis calculation."""
        line_a = GraphicLine(40, 0, 40, 30, "User.1")  # Vertical line
        line_b = GraphicLine(45, 0, 45, 30, "User.1")

        marker = create_fold_marker(line_a, line_b, 90.0)

        # Axis should be along the lines (vertical)
        assert abs(marker.axis[0]) < 0.01  # X component ~0
        assert abs(abs(marker.axis[1]) - 1.0) < 0.01  # Y component ~1

    def test_fold_marker_center(self):
        """Test fold marker center calculation."""
        line_a = GraphicLine(40, 0, 40, 30, "User.1")
        line_b = GraphicLine(45, 0, 45, 30, "User.1")

        marker = create_fold_marker(line_a, line_b, 90.0)

        # Center should be at (42.5, 15)
        assert abs(marker.center[0] - 42.5) < 0.01
        assert abs(marker.center[1] - 15.0) < 0.01

    def test_fold_marker_angle_radians(self):
        """Test angle_radians property."""
        line_a = GraphicLine(0, 0, 0, 10, "User.1")
        line_b = GraphicLine(5, 0, 5, 10, "User.1")

        marker = create_fold_marker(line_a, line_b, 90.0)
        assert abs(marker.angle_radians - math.pi / 2) < 0.01

        marker = create_fold_marker(line_a, line_b, 180.0)
        assert abs(marker.angle_radians - math.pi) < 0.01

    def test_fold_marker_negative_angle(self):
        """Test fold marker with negative angle."""
        line_a = GraphicLine(0, 0, 0, 10, "User.1")
        line_b = GraphicLine(5, 0, 5, 10, "User.1")

        marker = create_fold_marker(line_a, line_b, -90.0)
        assert marker.angle_degrees == -90.0
        # Radius uses absolute angle
        assert marker.radius > 0


class TestFindLinePairs:
    """Tests for line pairing algorithm."""

    def test_find_single_pair(self):
        """Test finding a single pair of parallel lines."""
        lines = [
            GraphicLine(0, 0, 0, 30, "User.1"),
            GraphicLine(5, 0, 5, 30, "User.1"),
        ]

        pairs = find_line_pairs(lines)
        assert len(pairs) == 1

    def test_find_multiple_pairs(self):
        """Test finding multiple pairs."""
        lines = [
            GraphicLine(0, 0, 0, 30, "User.1"),
            GraphicLine(5, 0, 5, 30, "User.1"),
            GraphicLine(50, 0, 50, 30, "User.1"),
            GraphicLine(55, 0, 55, 30, "User.1"),
        ]

        pairs = find_line_pairs(lines)
        assert len(pairs) == 2

    def test_no_pairs_perpendicular(self):
        """Test no pairs for perpendicular lines."""
        lines = [
            GraphicLine(0, 0, 10, 0, "User.1"),  # Horizontal
            GraphicLine(5, 0, 5, 10, "User.1"),  # Vertical
        ]

        pairs = find_line_pairs(lines)
        assert len(pairs) == 0

    def test_no_pairs_too_far(self):
        """Test no pairs for lines too far apart."""
        lines = [
            GraphicLine(0, 0, 0, 10, "User.1"),
            GraphicLine(100, 0, 100, 10, "User.1"),  # Very far
        ]

        pairs = find_line_pairs(lines)
        assert len(pairs) == 0

    def test_ignore_very_different_lengths(self):
        """Test that very different length lines aren't paired."""
        lines = [
            GraphicLine(0, 0, 0, 10, "User.1"),  # Short
            GraphicLine(5, 0, 5, 100, "User.1"),  # 10x longer
        ]

        pairs = find_line_pairs(lines)
        assert len(pairs) == 0


class TestDetectFoldMarkers:
    """Tests for full fold marker detection."""

    def test_detect_from_pcb_file(self, fold_pcb_path):
        """Test detecting fold markers from PCB file."""
        if not fold_pcb_path.exists():
            pytest.skip("Test data file not found")

        pcb = KiCadPCB.load(fold_pcb_path)
        markers = detect_fold_markers(pcb)

        assert len(markers) == 2

        # Check angles
        angles = sorted([m.angle_degrees for m in markers])
        assert -45 in angles or -45.0 in angles
        assert 90 in angles or 90.0 in angles

    def test_detect_empty_pcb(self, minimal_pcb_path):
        """Test detecting from PCB with no markers."""
        if not minimal_pcb_path.exists():
            pytest.skip("Test data file not found")

        pcb = KiCadPCB.load(minimal_pcb_path)
        markers = detect_fold_markers(pcb)

        assert len(markers) == 0

    def test_detect_pcb_without_dimensions(self, rectangle_pcb_path):
        """Test detecting from PCB with lines but no dimensions."""
        if not rectangle_pcb_path.exists():
            pytest.skip("Test data file not found")

        pcb = KiCadPCB.load(rectangle_pcb_path)
        markers = detect_fold_markers(pcb)

        # No markers on User.1 layer
        assert len(markers) == 0




class TestAngleParsingEdgeCases:
    """Edge case tests for _parse_angle_from_text."""

    def test_parse_zero_degrees(self):
        """Parsing '0°' should return 0.0."""
        val, label = _parse_angle_from_text("0°")
        assert val == 0.0
        assert label == ""

    def test_parse_negative_angle(self):
        """Parsing '-90°' should return -90.0."""
        val, label = _parse_angle_from_text("-90°")
        assert val == -90.0
        assert label == ""

    def test_parse_large_angle(self):
        """Parsing '350°' should return 350.0."""
        val, label = _parse_angle_from_text("350°")
        assert val == 350.0
        assert label == ""

    def test_parse_angle_with_leading_trailing_spaces(self):
        """Parsing ' 90° ' (with spaces) should still parse to 90.0."""
        val, label = _parse_angle_from_text(" 90° ")
        assert val == 90.0
        assert label == ""

    def test_parse_empty_string(self):
        """Parsing '' should return (None, '')."""
        val, label = _parse_angle_from_text("")
        assert val is None
        assert label == ""

    def test_parse_non_numeric(self):
        """Parsing 'auto' with no variables should return (None, '')."""
        val, label = _parse_angle_from_text("auto")
        assert val is None


class TestFoldMarkerEdgeCases:
    """Edge case tests for FoldMarker creation and properties."""

    def test_zero_angle_gives_infinite_radius(self):
        """FoldMarker with angle_degrees=0 should have infinite radius."""
        line_a = GraphicLine(0, 0, 0, 10, "User.1")
        line_b = GraphicLine(5, 0, 5, 10, "User.1")
        marker = create_fold_marker(line_a, line_b, 0.0)
        assert marker.radius == float('inf')

    def test_negative_angle_positive_radius(self):
        """FoldMarker with negative angle should still have positive radius."""
        line_a = GraphicLine(0, 0, 0, 10, "User.1")
        line_b = GraphicLine(5, 0, 5, 10, "User.1")
        marker = create_fold_marker(line_a, line_b, -45.0)
        assert marker.angle_degrees == -45.0
        assert marker.radius > 0

    def test_marker_axis_perpendicular_horizontal(self):
        """Verify perpendicular = (-axis_y, axis_x) for horizontal fold lines."""
        # Horizontal fold lines → axis is (1, 0), perp is (0, 1)
        line_a = GraphicLine(0, 0, 30, 0, "User.1")
        line_b = GraphicLine(0, 5, 30, 5, "User.1")
        marker = create_fold_marker(line_a, line_b, 90.0)
        perp = (-marker.axis[1], marker.axis[0])
        # Perp should be roughly (0, 1) or (0, -1)
        assert abs(abs(perp[1]) - 1.0) < 0.01
        assert abs(perp[0]) < 0.01

    def test_marker_center_is_midpoint_of_line_midpoints(self):
        """Center should be the midpoint between the two line midpoints."""
        line_a = GraphicLine(10, 0, 10, 20, "User.1")
        line_b = GraphicLine(20, 0, 20, 20, "User.1")
        marker = create_fold_marker(line_a, line_b, 90.0)
        # mid_a = (10, 10), mid_b = (20, 10) → center = (15, 10)
        assert marker.center[0] == pytest.approx(15.0, abs=0.01)
        assert marker.center[1] == pytest.approx(10.0, abs=0.01)

    def test_very_small_zone_width(self):
        """Very small zone_width with 90-degree angle gives tiny radius."""
        line_a = GraphicLine(0, 0, 0, 10, "User.1")
        line_b = GraphicLine(0.001, 0, 0.001, 10, "User.1")
        marker = create_fold_marker(line_a, line_b, 90.0)
        assert marker.zone_width == pytest.approx(0.001, abs=1e-4)
        expected_radius = 0.001 / math.radians(90.0)
        assert marker.radius == pytest.approx(expected_radius, rel=0.1)

    def test_marker_angle_radians_conversion(self):
        """angle_radians property must match math.radians(angle_degrees)."""
        line_a = GraphicLine(0, 0, 0, 10, "User.1")
        line_b = GraphicLine(5, 0, 5, 10, "User.1")
        for angle_deg in [30.0, 45.0, 60.0, 90.0, 120.0, -45.0, -90.0]:
            marker = create_fold_marker(line_a, line_b, angle_deg)
            assert marker.angle_radians == pytest.approx(
                math.radians(angle_deg), abs=1e-10
            )


class TestNamedAngles:
    """Angles written as a name or a formula, such as "ang", "-ang" or "2*ang"."""

    def test_names_used_by_the_folds_with_their_board_values(self, test_data_dir):
        pcb = KiCadPCB.load(test_data_dir / "h_shape.kicad_pcb")
        names = named_angles(pcb, detect_fold_markers(pcb))
        assert names == {"ang": 50.0, "ang2": 50.0}

    def test_names_are_in_natural_order(self, test_data_dir):
        pcb = KiCadPCB.load(test_data_dir / "h_shape.kicad_pcb")
        markers = detect_fold_markers(pcb)
        for marker, label in zip(markers, ["a10", "a2", "a1 + a2"]):
            marker.angle_label = label
        assert list(named_angles(pcb, markers[:3])) == ["a1", "a2", "a10"]

    @pytest.mark.parametrize("label, expected", [("a", 30), ("-a", -30), ("2*a - b", 65), ("a + 1.5", 31.5)])
    def test_expression_value(self, label, expected):
        assert angle_from_names(label, {"a": 30.0, "b": -5.0}) == pytest.approx(expected)

    def test_expression_uses(self):
        assert names_in("2*ang - b_2") == {"ang", "b_2"}
        assert names_in("") == set()

    @pytest.mark.parametrize("label", ["1/a", "a("])
    def test_expression_without_a_value(self, label):
        assert angle_from_names(label, {"a": 0.0}) is None


@pytest.mark.parametrize("before, shown, now, expected", [
    ({"a": 10}, {"a": 25}, {"a": 10}, {"a": 25}),            # tried out in the viewer
    ({"a": 10}, {"a": 25}, {"a": 40}, {"a": 40}),            # edited on the board
    ({"a": 10}, {"a": 25}, {"a": 10, "b": 5}, {"a": 25, "b": 5}),
    ({"a": 10}, {"a": 25}, {}, {}),
])
def test_named_angles_after_refresh(before, shown, now, expected):
    assert named_angles_after_refresh(before, shown, now) == expected


def test_radius_follows_the_angle(test_data_dir):
    marker = detect_fold_markers(KiCadPCB.load(test_data_dir / "h_shape.kicad_pcb"))[0]
    for angle in (90, -45):
        marker.angle_degrees = angle
        assert marker.radius == pytest.approx(marker.zone_width / math.radians(abs(angle)))
    marker.angle_degrees = 0
    assert marker.radius == math.inf


def marker_board(*lines, label="90\u00b0"):
    """A board with vertical lines at (x, stroke type) on User.1, and an angle that starts at x = 10."""
    shapes = "".join(f'''(gr_line (start {x} 0) (end {x} 20)
        (stroke (width 0.15) (type {stroke})) (layer "User.1"))''' for x, stroke in lines)
    return KiCadPCB.parse(f'''(kicad_pcb (version 20240108) (generator "test")
        (layers (0 "F.Cu" signal) (50 "User.1" user)) {shapes}
        (dimension (type leader) (layer "User.1") (pts (xy 10 10) (xy 10 30))
          (gr_text "{label}" (at 10 30) (layer "User.1"))))''')


@pytest.mark.parametrize("marker", ["solid", "default", "dash", "dot"])
@pytest.mark.parametrize("guide", ["solid", "default", "dash"])
def test_line_used_to_create_a_fold_is_not_an_edge_of_its_bend(marker, guide):
    """Create Fold leaves the selected line in the middle of the marker."""
    fold, = detect_fold_markers(marker_board((10, guide), (8, marker), (12, marker)))
    assert fold.zone_width == pytest.approx(4)
    assert fold.center[0] == pytest.approx(10)


def test_marker_moved_away_from_the_line_it_was_made_from():
    fold, = detect_fold_markers(marker_board((9, "solid"), (8, "dot"), (12, "dot")))
    assert fold.zone_width == pytest.approx(4)


def test_angle_may_start_on_a_line_of_its_marker():
    fold, = detect_fold_markers(marker_board((10, "solid"), (14, "solid"), (20, "solid"), (24, "solid")))
    assert fold.zone_width == pytest.approx(4)
    assert fold.center[0] == pytest.approx(12)


@pytest.mark.parametrize("strokes", [("solid", "solid"), ("solid", "dash")])
def test_markers_drawn_by_hand_may_have_solid_lines(strokes):
    fold, = detect_fold_markers(marker_board((8, strokes[0]), (12, strokes[1])))
    assert fold.zone_width == pytest.approx(4)
