"""
Where a piece of the folded board is in 3D, as exact shapes.

A flat region is moved as a whole (`Frame`). A bend is a piece of a cylinder
(`Bend`). `bend_transform.py` gives the same positions one point at a time. STEP
export needs the plane or the cylinder itself. No numpy here: STEP export must
work without it.
"""

import math
from dataclasses import dataclass

try:
    from .bend_transform import (
        _apply_rotation, _multiply_matrices, _rotation_matrix_around_axis, recipe_from_region, transform_point,
    )
    from .polygon_ops import point_in_polygon
    from .vectors import _add, _scale, _sub
except ImportError:
    from bend_transform import (
        _apply_rotation, _multiply_matrices, _rotation_matrix_around_axis, recipe_from_region, transform_point,
    )
    from polygon_ops import point_in_polygon
    from vectors import _add, _scale, _sub

NO_TURN = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

# A bend of less than this angle (radians) is flat
FLAT_ANGLE = 1e-6


@dataclass
class Frame:
    """Moves a flat piece of board: turn it, then shift it."""
    turn: tuple = NO_TURN
    shift: tuple = (0.0, 0.0, 0.0)

    def at(self, point, z: float = 0.0):
        """3D position of a point of the board, z above its top side."""
        return _add(self.direction((point[0], point[1], z)), self.shift)

    def direction(self, vector):
        return _apply_rotation(self.turn, vector)


class Bend:
    """A bend: positions are given by the distance `s` into the bend and `along` its axis."""

    def __init__(self, before: Frame, fold, from_back: bool):
        self.fold = fold
        self.angle = abs(fold.angle)
        self.radius = fold.radius
        self.up = 1.0 if fold.angle >= 0 else -1.0
        self._side = -1.0 if from_back else 1.0
        entry = _along(fold.center, fold.perp, -self._side * fold.zone_width / 2)
        self.axis = before.direction((*fold.axis, 0.0))
        self._forward = before.direction((*_times(fold.perp, self._side), 0.0))
        self._normal = before.direction((0.0, 0.0, 1.0))
        self.center = _add(before.at(entry), _scale(self._normal, self.up * self.radius))

    def local(self, point):
        """(s, along) of a point of the board."""
        dx, dy = point[0] - self.fold.center[0], point[1] - self.fold.center[1]
        across = dx * self.fold.perp[0] + dy * self.fold.perp[1]
        return (self._side * across + self.fold.zone_width / 2, dx * self.fold.axis[0] + dy * self.fold.axis[1])

    def normal(self, point):
        """Direction away from the top side of the board."""
        turned = self.local(point)[0] / self.radius
        return _sub(_scale(self._normal, math.cos(turned)), _scale(self._forward, self.up * math.sin(turned)))

    def axis_point(self, point):
        """Point of the cylinder's axis beside a point of the board."""
        return _add(self.center, _scale(self.axis, self.local(point)[1]))

    def radius_at(self, z: float) -> float:
        """Radius of the cylinder z above the top side."""
        return self.radius - self.up * z

    def at(self, point, z: float = 0.0):
        return _add(self.axis_point(point), _scale(self.normal(point), z - self.up * self.radius))


def region_shape(region):
    """`Frame` of a flat region, or `Bend` of a bend."""
    recipe = recipe_from_region(region)
    if recipe and recipe[-1][1] == "IN_ZONE" and abs(recipe[-1][0].angle) > FLAT_ANGLE:
        fold, _, from_back = recipe[-1]
        return Bend(_frame_after(recipe[:-1]), fold, from_back)
    return _frame_after(recipe)


def part_frame(point, regions) -> Frame:
    """Movement of a rigid part that is fixed to the board at a point.

    A part on a bend keeps its shape and touches the bend at that point. A part
    beside the board, or in a hole, moves with the nearest region.
    """
    region = _region_at(point, regions)
    if region is None:
        return Frame()
    shape = region_shape(region)
    if isinstance(shape, Frame):
        return shape
    before = _frame_after(recipe_from_region(region)[:-1])
    turn = _rotation_matrix_around_axis(shape.axis, shape.up * shape._side * shape.local(point)[0] / shape.radius)
    turn = _multiply_matrices(turn, before.turn)
    return Frame(turn, _sub(shape.at(point), _apply_rotation(turn, (point[0], point[1], 0.0))))


def _frame_after(recipe) -> Frame:
    """Movement of what lies beyond the folds of a recipe."""
    if not recipe:
        return Frame()
    turn = NO_TURN
    for fold, kind, from_back in recipe:
        if kind == "AFTER":
            axis = _apply_rotation(turn, (*fold.axis, 0.0))
            turn = _multiply_matrices(_rotation_matrix_around_axis(axis, -fold.angle if from_back else fold.angle), turn)
    on_board = recipe[-1][0].center
    return Frame(turn, _sub(transform_point(on_board, recipe), _apply_rotation(turn, (*on_board, 0.0))))


def _region_at(point, regions):
    for region in regions or []:
        if point_in_polygon(point, region.outline):
            return region
    return min(regions or [], key=lambda r: _distance_to_outline(point, r.outline), default=None)


def _distance_to_outline(point, outline) -> float:
    nearest = math.inf
    for (ax, ay), (bx, by) in zip(outline, outline[1:] + outline[:1]):
        dx, dy = bx - ax, by - ay
        length2 = dx * dx + dy * dy
        t = ((point[0] - ax) * dx + (point[1] - ay) * dy) / length2 if length2 else 0.0
        t = min(1.0, max(0.0, t))
        nearest = min(nearest, math.hypot(point[0] - ax - t * dx, point[1] - ay - t * dy))
    return nearest


def _along(point, direction, distance):
    return point[0] + distance * direction[0], point[1] + distance * direction[1]


def _times(vector, factor):
    return vector[0] * factor, vector[1] * factor
