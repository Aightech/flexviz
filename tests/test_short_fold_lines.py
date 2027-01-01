"""Fold lines that stop a little before the edge of the board."""

import math
from collections import defaultdict

import pytest

from bend_transform import recipe_from_region, transform_point
from markers import FoldMarker
from planar_subdivision import split_board_into_regions
from polygon_ops import signed_area

# A body (y 0 to 10) with a tail 6 wide that hangs below it (x 10 to 16, y -12 to 0)
BOARD = [(0, 0), (10, 0), (10, -12), (16, -12), (16, 0), (30, 0), (30, 10), (0, 10)]


def horizontal_fold(x1, x2, y=-1.0, width=2.0, angle=-180.0):
    low, high = y - width / 2, y + width / 2
    return FoldMarker((x1, low), (x2, low), (x1, high), (x2, high), angle, width, (1.0, 0.0), ((x1 + x2) / 2, y))


def vertical_fold(x, width=2.0, angle=90.0):
    return FoldMarker((x - width / 2, 0), (x - width / 2, 10), (x + width / 2, 0), (x + width / 2, 10),
                      angle, width, (0.0, 1.0), (x, 5.0))


def gaps(regions):
    """Edges that two regions share on the flat board, but not on the folded one."""
    shared = defaultdict(list)
    for region in regions:
        for p, q in zip(region.outline, region.outline[1:] + region.outline[:1]):
            shared[frozenset((round(x, 6), round(y, 6)) for x, y in (p, q))].append(region)
    found = []
    for edge, pair in shared.items():
        if len(pair) == 2 and len(edge) == 2:
            a, b = (recipe_from_region(region) for region in pair)
            if any(math.dist(transform_point(p, a), transform_point(p, b)) > 1e-6 for p in edge):
                found.append(sorted(edge))
    return found


def area(regions):
    return sum(abs(signed_area(r.outline)) - sum(abs(signed_area(h)) for h in r.holes) for r in regions)


@pytest.mark.parametrize("x1, x2", [(10, 16), (10.5, 16), (10, 15.5), (10.5, 15.5), (9.5, 16.5)])
def test_fold_line_that_almost_reaches_the_edge_still_folds(x1, x2):
    regions = split_board_into_regions(BOARD, [], [horizontal_fold(x1, x2)])
    kinds = sorted(r.fold_recipe[0][1] if r.fold_recipe else "" for r in regions)
    assert len(regions) == 3 and "IN_ZONE" in kinds
    assert gaps(regions) == []
    assert area(regions) == pytest.approx(300 + 72)


def test_extended_line_stops_at_the_next_fold():
    """The body is notched at x = 10, and another fold begins just left of the tail's fold line."""
    board = [(0, 0), (9, 0), (9.5, -0.1), (10, -0.5), (10, -12), (16, -12), (16, 0), (30, 0), (30, 10), (0, 10)]
    tail, body = horizontal_fold(10, 16), vertical_fold(8.25)  # bends from x = 7.25 to 9.25
    regions = split_board_into_regions(board, [], [tail, body])

    strips = [r for r in regions if any(e[0] is tail and e[1] == "IN_ZONE" for e in r.fold_recipe)]
    assert len(strips) == 1
    assert min(x for x, _ in strips[0].outline) == pytest.approx(9.25)
    assert not any(e[0] is body and e[1] == "IN_ZONE" for e in strips[0].fold_recipe)
    # Only the sliver where the two bends touch (0.05 mm) can tear
    assert all(math.dist(*edge) < 0.06 for edge in gaps(regions))
    assert area(regions) == pytest.approx(abs(signed_area(board)))


def test_line_that_covers_a_small_part_is_not_extended():
    """Extending it would fold a part of the board that the user did not mark."""
    regions = split_board_into_regions(BOARD, [], [horizontal_fold(0, 5, y=5)])
    assert len(regions) == 1
