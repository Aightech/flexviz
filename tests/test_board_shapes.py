"""Board outlines and layer shapes, for every way KiCad can draw them."""

import math

import pytest

from kicad_parser import KiCadPCB
from geometry import extract_geometry

EDGE = '(layer "Edge.Cuts")'


def board(body):
    return KiCadPCB.parse(
        f'(kicad_pcb (version 20250114) (general (thickness 0.2)) {body})')


def area(vertices):
    v = list(vertices)
    return abs(sum(v[i][0] * v[(i + 1) % len(v)][1] - v[(i + 1) % len(v)][0] * v[i][1]
                   for i in range(len(v)))) / 2


def outline_area(body):
    return area(extract_geometry(board(body)).outline.vertices)


STADIUM_PTS = ('(pts (xy 0 0) (arc (start 10 0) (mid 12 2) (end 10 4)) '
               '(xy 0 4) (arc (start 0 4) (mid -2 2) (end 0 0)))')
STADIUM_AREA = 40 + math.pi * 4


class TestOutlineShapes:
    def test_polygon(self):
        assert outline_area(
            f'(gr_poly (pts (xy 0 0) (xy 10 0) (xy 10 5) (xy 0 5)) {EDGE})') == pytest.approx(50)

    def test_polygon_with_arcs_keeps_point_order(self):
        assert outline_area(f'(gr_poly {STADIUM_PTS} {EDGE})') == pytest.approx(STADIUM_AREA, rel=0.03)

    def test_circle_is_the_outline_not_a_hole(self):
        geom = extract_geometry(board(f'(gr_circle (center 5 5) (end 15 5) {EDGE})'))
        assert area(geom.outline.vertices) == pytest.approx(math.pi * 100, rel=0.02)
        assert geom.cutouts == []

    def test_circle_inside_outline_stays_a_hole(self):
        geom = extract_geometry(board(
            f'(gr_rect (start 0 0) (end 20 20) {EDGE}) (gr_circle (center 5 5) (end 7 5) {EDGE})'))
        assert area(geom.outline.vertices) == pytest.approx(400)
        assert len(geom.cutouts) == 1

    def test_hole_in_round_board(self):
        geom = extract_geometry(board(
            f'(gr_circle (center 0 0) (end 10 0) {EDGE}) (gr_circle (center 0 0) (end 2 0) {EDGE})'))
        assert area(geom.outline.vertices) == pytest.approx(math.pi * 100, rel=0.02)
        assert len(geom.cutouts) == 1

    def test_bezier_edge(self):
        # Symmetric bulge: area under the cubic is 3/5 * bulge * height + rectangle
        body = (f'(gr_line (start 0 0) (end 10 0) {EDGE})'
                f'(gr_curve (pts (xy 10 0) (xy 15 0) (xy 15 10) (xy 10 10)) {EDGE})'
                f'(gr_line (start 10 10) (end 0 10) {EDGE})'
                f'(gr_line (start 0 10) (end 0 0) {EDGE})')
        assert outline_area(body) == pytest.approx(130, rel=0.01)

    def test_two_arcs_form_an_outline(self):
        body = (f'(gr_arc (start -5 0) (mid 0 -5) (end 5 0) {EDGE})'
                f'(gr_arc (start 5 0) (mid 0 5) (end -5 0) {EDGE})')
        assert outline_area(body) == pytest.approx(math.pi * 25, rel=0.03)

    def test_rounded_rectangle(self):
        body = f'(gr_rect (start 0 0) (end 20 10) (radius 2) {EDGE})'
        assert outline_area(body) == pytest.approx(200 - (4 - math.pi) * 4, rel=0.01)

    def test_polygon_cutout_in_rectangle(self):
        geom = extract_geometry(board(
            f'(gr_rect (start 0 0) (end 20 20) {EDGE})'
            f'(gr_poly (pts (xy 2 2) (xy 6 2) (xy 6 6) (xy 2 6)) {EDGE})'))
        assert len(geom.outline.vertices) == 4
        assert [round(area(c.vertices), 3) for c in geom.cutouts] == [16]


class TestOutlineInsideFootprint:
    def test_rectangle_is_moved_with_the_footprint(self):
        geom = extract_geometry(board(
            f'(footprint "x" (layer "F.Cu") (at 100 50) (fp_rect (start 0 0) (end 10 4) {EDGE}))'))
        box = geom.outline.bounding_box
        assert (box.min_x, box.min_y, box.max_x, box.max_y) == pytest.approx((100, 50, 110, 54))

    def test_lines_rotate_like_pads_do(self):
        lines = ''.join(
            f'(fp_line (start {a} {b}) (end {c} {d}) {EDGE})'
            for a, b, c, d in [(0, 0, 10, 0), (10, 0, 10, 4), (10, 4, 0, 4), (0, 4, 0, 0)])
        geom = extract_geometry(board(
            f'(footprint "x" (layer "F.Cu") (at 0 0 90) {lines}'
            '(pad "1" smd rect (at 10 4 90) (size 1 1) (layers "F.Cu")))'))
        pad = geom.all_pads[0].center
        assert any(math.dist(pad, v) < 1e-6 for v in geom.outline.vertices)

    def test_circle_is_a_cutout(self):
        geom = extract_geometry(board(
            f'(gr_rect (start 0 0) (end 20 20) {EDGE})'
            f'(footprint "x" (layer "F.Cu") (at 10 10) (fp_circle (center 0 0) (end 3 0) {EDGE}))'))
        assert len(geom.cutouts) == 1
        assert area(geom.cutouts[0].vertices) == pytest.approx(math.pi * 9, rel=0.1)  # holes are drawn coarsely


class TestLayerPolygons:
    def test_arc_polygon_keeps_point_order(self):
        poly = board(f'(gr_poly {STADIUM_PTS} (layer "User.2"))').get_layer_polygons("User.2")[0]
        assert area(poly.vertices) == pytest.approx(STADIUM_AREA, rel=0.03)
        assert [s['type'] for s in poly.segments].count('arc') == 2

    def test_plain_rectangle(self):
        polys = board('(gr_rect (start 0 0) (end 4 3) (layer "User.2"))').get_layer_polygons("User.2")
        assert [area(p.vertices) for p in polys] == [12]


class TestStepExportOfNewOutlines:
    @pytest.mark.parametrize("body", [
        f'(gr_circle (center 5 5) (end 15 5) {EDGE})',
        f'(gr_poly {STADIUM_PTS} {EDGE})',
    ])
    def test_native_export_writes_one_solid(self, tmp_path, body):
        from step_export import board_to_step_native
        pcb = board(body)
        out = tmp_path / "b.step"
        assert board_to_step_native(extract_geometry(pcb), [], str(out), pcb=pcb)
        assert out.read_text().count("MANIFOLD_SOLID_BREP") == 1
