"""The display layers: what is drawn, and that it follows the folded surface."""

import math

import numpy as np
import pytest

from bend_transform import recipe_from_region, transform_point_and_normal
from flat_mesh import cut, merged_mesh, polygon_normals
from folding import Folding, split_board
from geometry import (
    BoardGeometry, BoundingBox, ComponentGeometry, LineSegment, PadGeometry, Polygon, extract_geometry,
)
from kicad_parser import KiCadPCB
from layers import (
    build_board_layer, build_components_layer, build_pads_layer, build_stiffeners_layer,
    build_traces_layer,
)
from markers import FoldMarker, detect_fold_markers
from stiffener import StiffenerRegion


def fold_at(x, angle=90.0, width=5.0, height=30.0):
    """A fold across the board, with its bend from x - width/2 to x + width/2."""
    a, b = x - width / 2, x + width / 2
    return FoldMarker((a, 0), (a, height), (b, 0), (b, height), angle, width,
                      width / math.radians(abs(angle)), (0.0, -1.0), (x, height / 2))


def rectangle(traces=(), pads=(), components=(), cutouts=(), layer="F.Cu", size=(120, 30)):
    w, h = size
    board = BoardGeometry(outline=Polygon([(0, 0), (w, 0), (w, h), (0, h)]), thickness=0.2)
    board.cutouts = [Polygon(c) for c in cutouts]
    board.traces = {layer: list(traces)}
    board.components = list(components)
    if pads:
        board.components.append(ComponentGeometry("J1", "", (20, 15), 0, BoundingBox(0, 0, 1, 1), list(pads), layer))
    return board


def prepare(board, markers, apply_bend=True):
    folding = Folding(split_board(board, markers))
    folding.update(apply_bend)
    return folding


def triangles(mesh, folding):
    folding.update()
    return mesh.world(folding)[0].reshape(-1, 3, 3)


def area(tris):
    return np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum() / 2


@pytest.fixture
def h_shape(test_data_dir):
    pcb = KiCadPCB.load(test_data_dir / "h_shape.kicad_pcb")
    return extract_geometry(pcb), detect_fold_markers(pcb)


# -- cutting -----------------------------------------------------------------------

def polygon_area(polygons):
    return sum(area(polygons[:, [0, i, i + 1]]) for i in range(1, polygons.shape[1] - 1))


@pytest.mark.parametrize("level,below,above", [(0.5, 0.375, 0.125), (-1, 0, 0.5), (2, 0.5, 0), (1, 0.5, 0)])
def test_cut_keeps_the_area(level, below, above):
    triangle = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=float)
    low, _, high, _ = cut(triangle, np.array([7]), triangle[:, :, 0] - level)
    assert polygon_area(low) == pytest.approx(below)
    assert polygon_area(high) == pytest.approx(above)


def test_cut_through_a_corner_keeps_the_winding_and_the_source():
    triangle = np.array([[[-1, 0, 0], [0, 1, 0], [1, 0, 0]]], dtype=float)
    low, low_source, high, high_source = cut(triangle, np.array([7]), triangle[:, :, 0])
    assert list(low_source) == list(high_source) == [7]
    assert polygon_normals(low)[0][2] == polygon_normals(high)[0][2] == -1


# -- traces --------------------------------------------------------------------------

def test_trace_away_from_folds_is_two_triangles():
    board = rectangle([LineSegment((5, 15), (40, 15), 0.5, "F.Cu")])
    folding = prepare(board, [fold_at(70)])
    assert build_traces_layer(board, folding).triangle_count == 2


@pytest.mark.parametrize("ends", [((5, 15), (115, 15)), ((5, 5), (115, 25))], ids=["straight", "oblique"])
@pytest.mark.parametrize("layer,height", [("F.Cu", 0.05), ("B.Cu", -0.25)])
def test_trace_follows_the_surface(ends, layer, height):
    board = rectangle([LineSegment(*ends, 2.0, layer)], layer=layer)
    marker = fold_at(70, 120)
    folding = prepare(board, [marker])
    mesh = build_traces_layer(board, folding, strips=6)

    marker.angle_degrees = 0
    flat = triangles(mesh, folding)
    marker.angle_degrees = 120
    bent = triangles(mesh, folding)

    assert area(flat) == pytest.approx(2.0 * math.dist(*ends), rel=1e-5)
    regions = folding.locate(flat.mean(axis=1)[:, :2])
    for before, after, region in zip(flat, bent, regions):
        recipe = recipe_from_region(folding.regions[region])
        for corner, position in zip(before, after):
            surface, n = transform_point_and_normal(tuple(corner[:2]), recipe)
            assert position == pytest.approx([p + height * c for p, c in zip(surface, n)], abs=1e-4)


def test_bend_is_cut_into_strips():
    board = rectangle([LineSegment((5, 15), (115, 15), 0.5, "F.Cu")])
    folding = prepare(board, [fold_at(70)])
    assert build_traces_layer(board, folding, strips=8).triangle_count == 2 * (1 + 8 + 1)


def test_normals_turn_with_the_surface():
    board = rectangle([LineSegment((5, 15), (115, 15), 0.5, "F.Cu")])
    folding = prepare(board, [fold_at(70, 90)])
    points, normals = build_traces_layer(board, folding).world(folding)
    assert np.linalg.norm(normals, axis=1) == pytest.approx(1)
    start, end = points[:, 0] < 50, points[:, 2] > 10
    assert normals[start] == pytest.approx(np.tile([0, 0, 1], (start.sum(), 1)), abs=1e-6)
    assert np.abs(normals[end][:, 2]).max() < 1e-6


def test_trace_over_a_hole_still_follows_the_board():
    hole = [(80, 10), (90, 10), (90, 20), (80, 20)]
    board = rectangle([LineSegment((82, 15), (88, 15), 0.5, "F.Cu")], cutouts=[hole])
    folding = prepare(board, [fold_at(70, 90)])
    assert triangles(build_traces_layer(board, folding), folding)[:, :, 2].min() > 10


def test_zero_length_trace_is_a_square():
    board = rectangle([LineSegment((5, 15), (5, 15), 0.5, "F.Cu")])
    folding = prepare(board, [])
    assert area(triangles(build_traces_layer(board, folding), folding)) == pytest.approx(0.25, rel=1e-5)


# -- pads ------------------------------------------------------------------------------

@pytest.mark.parametrize("shape,size,drill,expected", [
    ("rect", (2, 1), 0, 2.0),
    ("circle", (2, 2), 0, math.pi),
    ("circle", (2, 2), 1, math.pi * 0.75),
    ("rect", (2, 2), 1, 4 - math.pi / 4),
    ("rect", (1, 1), 3, 0.0),
])
def test_pad_area(shape, size, drill, expected):
    board = rectangle(pads=[PadGeometry((20, 15), shape, size, 30, drill, "F.Cu")])
    folding = prepare(board, [])
    assert area(triangles(build_pads_layer(board, folding), folding)) == pytest.approx(expected, rel=0.06, abs=1e-9)


def test_pad_across_a_bend_follows_it():
    board = rectangle(pads=[PadGeometry((70, 15), "rect", (10, 2), 0, 0, "F.Cu")])
    folding = prepare(board, [fold_at(70, 90)])
    tris = triangles(build_pads_layer(board, folding), folding)
    assert tris[:, :, 2].min() == pytest.approx(0.08, abs=1e-4)
    assert tris[:, :, 2].max() > 4


def test_pad_outside_the_board_is_not_drawn():
    board = rectangle(pads=[PadGeometry((200, 15), "rect", (2, 2), 0, 0, "F.Cu")])
    assert build_pads_layer(board, prepare(board, [fold_at(70)])).triangle_count == 0


# -- component boxes -----------------------------------------------------------------------

def component(x, layer="F.Cu", half=2):
    return ComponentGeometry(reference="U1", value="", center=(x, 15), angle=0, layer=layer, pads=[],
                             bounding_box=BoundingBox(x - half, 13, x + half, 17))


@pytest.mark.parametrize("x", [20, 69, 100])
@pytest.mark.parametrize("layer", ["F.Cu", "B.Cu"])
def test_component_box_stays_rigid(x, layer):
    board = rectangle(components=[component(x, layer, half=6)])
    marker = fold_at(70, 90)
    folding = prepare(board, [marker])
    mesh = build_components_layer(board, folding, component_height=2.0)
    bent = triangles(mesh, folding)
    marker.angle_degrees = 0
    flat = triangles(mesh, folding)

    def edges(tris):
        return np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2)
    assert edges(bent) == pytest.approx(edges(flat), abs=1e-4)
    low, high = flat[:, :, 2].min(), flat[:, :, 2].max()
    assert (low, high) == pytest.approx((0, 2) if layer == "F.Cu" else (-2.2, -0.2), abs=1e-6)


# -- stiffeners --------------------------------------------------------------------------------

@pytest.mark.parametrize("side,low,high", [("top", 0, 0.3), ("bottom", -0.5, -0.2)])
def test_stiffener_sits_on_its_side(side, low, high):
    square, hole = [(5, 5), (15, 5), (15, 15), (5, 15)], [(8, 8), (12, 8), (12, 12), (8, 12)]
    stiffener = StiffenerRegion(outline=square, side=side, thickness=0.3, layer="User.2", cutouts=[hole])
    board = rectangle()
    folding = prepare(board, [fold_at(70)])
    tris = triangles(build_stiffeners_layer(board, folding, [stiffener]), folding)
    assert (tris[:, :, 2].min(), tris[:, :, 2].max()) == pytest.approx((low, high), abs=1e-6)
    assert area(tris) == pytest.approx(2 * (100 - 16) + 0.3 * (40 + 16), rel=1e-4)


# -- board ---------------------------------------------------------------------------------------

def test_flat_board_has_the_area_of_a_slab_with_a_hole():
    board = rectangle(cutouts=[[(10, 10), (20, 10), (20, 20), (10, 20)]])
    folding = prepare(board, [])
    tris = triangles(build_board_layer(board, folding), folding)
    assert area(tris) == pytest.approx(2 * (3600 - 100) + 0.2 * (300 + 40), rel=1e-5)


def test_walls_face_outwards():
    board = rectangle(cutouts=[[(50, 10), (70, 10), (70, 20), (50, 20)]])
    folding = prepare(board, [])
    points, normals = build_board_layer(board, folding).world(folding)
    wall = np.abs(normals[:, 2]) < 0.5
    hole = np.abs(points - [60, 15, -0.1]).max(axis=1) < 10.01
    outwards = ((points - [60, 15, -0.1]) * normals).sum(axis=1)
    assert (outwards[wall & ~hole] > 0).all()
    assert (outwards[wall & hole] < 0).all()


def test_bent_board_keeps_its_length(h_shape):
    """A bend only curls the board: folding must not stretch or tear it."""
    board, markers = h_shape
    folding = prepare(board, markers)
    mesh = build_board_layer(board, folding, strips=32)
    bent = area(triangles(mesh, folding))
    for marker in markers:
        marker.angle_degrees = 0
    assert bent == pytest.approx(area(triangles(mesh, folding)), rel=0.01)


def test_debug_colours_differ_between_neighbours():
    board = rectangle()
    mesh = build_board_layer(board, prepare(board, [fold_at(70)]), debug_regions=True)
    assert len(np.unique(mesh.colors, axis=0)) == 3


def test_empty_board_gives_empty_layers():
    board = BoardGeometry(outline=Polygon([]), thickness=1.6)
    folding = prepare(board, [])
    for build in (build_board_layer, build_traces_layer, build_pads_layer, build_components_layer):
        assert build(board, folding).triangle_count == 0


@pytest.mark.parametrize("name", ["h_shape", "with_fold", "neubondV4_simple"])
def test_every_layer_of_a_real_board_folds_up(name, test_data_dir):
    pcb = KiCadPCB.load(test_data_dir / f"{name}.kicad_pcb")
    board = extract_geometry(pcb)
    folding = prepare(board, detect_fold_markers(pcb))
    for build in (build_board_layer, build_traces_layer, build_pads_layer, build_components_layer):
        mesh = build(board, folding)
        folding.update()
        points, normals = mesh.world(folding)
        assert np.isfinite(points).all() and np.isfinite(normals).all()
    assert build_board_layer(board, folding).triangle_count > 0


def test_export_merges_the_folded_layers(tmp_path):
    board = rectangle([LineSegment((5, 15), (40, 15), 0.5, "F.Cu")])
    folding = prepare(board, [fold_at(70)])
    layers = [build_board_layer(board, folding), build_traces_layer(board, folding)]
    mesh = merged_mesh([(layer, folding) for layer in layers])
    assert len(mesh.faces) == sum(layer.triangle_count for layer in layers)
    assert len(mesh.vertices) < len(mesh.faces) * 3  # shared corners are stored once
    assert len(mesh.normals) == len(mesh.colors) == len(mesh.faces)
    mesh.to_stl(tmp_path / "out.stl")
    assert (tmp_path / "out.stl").read_text().count("facet normal") == len(mesh.faces)
