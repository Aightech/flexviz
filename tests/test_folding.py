"""Moving whole regions at once must agree with the point-by-point fold maths."""

import math
import random

import numpy as np
import pytest

from bend_transform import recipe_from_region, transform_point_and_normal
from folding import Folding, split_board
from geometry import extract_geometry
from kicad_parser import KiCadPCB
from markers import detect_fold_markers

BOARDS = ["h_shape.kicad_pcb", "with_fold.kicad_pcb"]


@pytest.fixture(params=BOARDS)
def board(request, test_data_dir):
    pcb = KiCadPCB.load(test_data_dir / request.param)
    return extract_geometry(pcb), detect_fold_markers(pcb)


def points_in(region, folding, rng, count=12):
    """Random points inside a region."""
    xs, ys = zip(*region.outline)
    found = []
    for _ in range(4000):
        point = (rng.uniform(min(xs), max(xs)), rng.uniform(min(ys), max(ys)))
        if folding.locate(np.array([point]))[0] == region.index:
            found.append(point)
            if len(found) == count:
                break
    return found


def fold_points(folding, region_index, points, heights):
    group = folding.region_group[region_index]
    flat = np.column_stack([np.array(points), heights])
    local = folding.to_local(flat, group)
    up = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    return folding.to_world(local, up, group)


@pytest.mark.parametrize("seed", range(4))
def test_matches_point_by_point_maths(board, seed):
    geometry, markers = board
    rng = random.Random(seed)
    for marker in markers:
        marker.angle_degrees = rng.choice([-1, 1]) * rng.uniform(1, 200)
    folding = Folding(split_board(geometry, markers))
    folding.update()
    assert len(folding.regions) > len(markers)

    for region in folding.regions:
        points = points_in(region, folding, rng)
        assert points
        heights = [rng.uniform(-2, 2) for _ in points]
        positions, normals = fold_points(folding, region.index, points, heights)
        for point, h, position, normal in zip(points, heights, positions, normals):
            surface, n = transform_point_and_normal(point, recipe_from_region(region))
            expected = [s + h * c for s, c in zip(surface, n)]
            assert position == pytest.approx(expected, abs=1e-9)
            assert normal == pytest.approx(n, abs=1e-9)


@pytest.mark.parametrize("angle", [0.0, 1e-7])
def test_zero_angle_is_flat(board, angle):
    geometry, markers = board
    for marker in markers:
        marker.angle_degrees = angle
    folding = Folding(split_board(geometry, markers))
    folding.update()
    for region in folding.regions:
        points = points_in(region, folding, random.Random(1), count=3)
        positions, _ = fold_points(folding, region.index, points, [0.5] * len(points))
        assert positions == pytest.approx(np.array([(x, y, 0.5) for x, y in points]), abs=1e-5)


def test_bending_can_be_switched_off(board):
    geometry, markers = board
    folding = Folding(split_board(geometry, markers))
    folding.update(apply_bend=False)
    for matrix in [folding.matrices[g] for g in range(len(folding.groups)) if folding.groups[g].rigid]:
        assert matrix == pytest.approx(np.eye(4), abs=1e-9)


def test_regions_with_the_same_folds_share_a_group(board):
    geometry, markers = board
    folding = Folding(split_board(geometry, markers))
    assert len(folding.groups) <= 2 * len(markers) + 1


def test_rigid_part_in_a_bend_sits_tangent_to_the_surface(board):
    geometry, markers = board
    folding = Folding(split_board(geometry, markers))
    bend = next(r for r in folding.regions if not folding.groups[folding.region_group[r.index]].rigid)
    point = points_in(bend, folding, random.Random(2), count=1)[0]
    group = folding.anchor_group(point)
    assert folding.groups[group].rigid
    folding.update()
    position, normal = (v[:3] for v in (
        folding.matrices[group] @ [point[0], point[1], 0, 1],
        folding.matrices[group] @ [0, 0, 1, 0]))
    surface, n = transform_point_and_normal(point, recipe_from_region(bend))
    assert position == pytest.approx(surface, abs=1e-9)
    assert normal == pytest.approx(n, abs=1e-9)


def test_locate_gives_the_nearest_region_outside_the_board(board):
    geometry, markers = board
    folding = Folding(split_board(geometry, markers))
    box = geometry.outline.bounding_box
    far = np.array([(box.min_x - 3, box.min_y - 3)])
    assert folding.locate(far)[0] == -1
    assert folding.locate(far, nearest=True)[0] >= 0


def test_board_without_folds_is_one_rigid_region(board):
    geometry, _ = board
    folding = Folding(split_board(geometry, []))
    folding.update()
    assert len(folding.regions) == len(folding.groups) == 1
    assert folding.matrices[0] == pytest.approx(np.eye(4))


def test_old_maths_survives_a_zero_angle(board):
    """STEP export and the reference above must not divide by a zero angle."""
    geometry, markers = board
    for marker in markers:
        marker.angle_degrees = 0.0
    for region in split_board(geometry, markers):
        x, y, z = transform_point_and_normal(region.representative_point, recipe_from_region(region))[0]
        assert not math.isnan(x + y + z)
        assert z == pytest.approx(0, abs=1e-9)
