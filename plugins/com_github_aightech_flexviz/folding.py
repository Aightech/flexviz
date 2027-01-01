"""Moves whole regions of the board at once when a fold angle changes.

Every flat region moves as one rigid block, so one 4x4 matrix places all its
points. A bend is a rigid block too, holding a strip that is curled around the
bend's start line. Changing one angle therefore needs new matrices and a new
curl for that single strip, never a pass over all points.

Regions with the same fold recipe move together and share a *group*. A group is
either:

- rigid: its points are stored in board coordinates (x, y, height), or
- a bend: its points are stored unrolled, as (along, s, height). `along` runs
  along the fold line, and `s` is the distance from the line where the bend is
  entered: positive in the fold's perpendicular direction, negative when the
  bend is entered from the back.

With k = angle / zone width, a point at s is turned by s*k and lands at
(along, sin(s*k)/k, (1 - cos(s*k))/k). The same formula covers both entry
sides, because s and the turn change sign together.

bend_transform.py does the same maths one point at a time, for STEP export. The
tests compare the two.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    from .geometry import refine_outline_for_folds
    from .planar_subdivision import split_board_into_regions
    from .regions import Region
except ImportError:
    from geometry import refine_outline_for_folds
    from planar_subdivision import split_board_into_regions
    from regions import Region


def split_board(board, markers) -> list:
    """Cut the board at its bends. Without folds, the board is one region."""
    if not board.outline.vertices:
        return []
    outline = board.outline
    if markers and outline.segments:
        outline = refine_outline_for_folds(outline, markers)
    points = [(v[0], v[1]) for v in outline.vertices]
    holes = [[(v[0], v[1]) for v in c.vertices] for c in (board.cutouts or [])]
    if not markers:
        return [Region(outline=points, holes=holes, index=0)]
    return split_board_into_regions(points, holes, markers, num_bend_subdivisions=1)


@dataclass
class Group:
    """Regions, or parts on them, that move together."""
    steps: tuple                    # ((fold, kind, from_back), ...) leading here
    rigid: bool
    fold: Optional[object] = None   # the bend, for bends and for parts on a bend
    side: int = 1                   # -1 when the bend is entered from the back
    s: float = 0.0                  # where a rigid part sits on its bend


class Folding:
    """Where every region of the board is, for the current fold angles."""

    def __init__(self, regions: list):
        self.regions = regions
        self.groups: list = []
        self.region_group: list = []
        self._group_ids: dict = {}
        self._outlines = [np.asarray(r.outline, dtype=float) for r in regions]
        for region in regions:
            self.region_group.append(self._region_group(region))
        self.bends = self._find_bends()
        self.matrices = np.tile(np.eye(4), (len(self.groups), 1, 1))
        self.curvatures = np.zeros(len(self.groups))
        self._apply_bend = True

    # -- groups ----------------------------------------------------------------

    def _region_group(self, region) -> int:
        steps = []
        for entry in region.fold_recipe:
            steps.append((entry[0], entry[1], bool(entry[2]) if len(entry) > 2 else False))
            if entry[1] == "IN_ZONE":
                break
        if steps and steps[-1][1] == "IN_ZONE":
            return self._add_group(Group(tuple(steps), False, steps[-1][0], -1 if steps[-1][2] else 1))
        return self._add_group(Group(tuple(steps), True))

    def _add_group(self, group: Group) -> int:
        key = (tuple((id(fold), kind, back) for fold, kind, back in group.steps), group.rigid, group.s)
        if key not in self._group_ids:
            self._group_ids[key] = len(self.groups)
            self.groups.append(group)
        return self._group_ids[key]

    def _find_bends(self) -> list:
        """(fold, low corner, high corner) of the area each fold bends."""
        boxes: dict = {}
        for outline, index in zip(self._outlines, self.region_group):
            if not self.groups[index].rigid:
                fold = self.groups[index].fold
                _, low, high = boxes.get(id(fold), (fold, outline[0], outline[0]))
                boxes[id(fold)] = (fold, np.minimum(low, outline.min(axis=0)), np.maximum(high, outline.max(axis=0)))
        return list(boxes.values())

    def anchor_group(self, point) -> int:
        """Group for a rigid part, such as a component, fixed to the board at a point."""
        region = int(self.locate(np.array([point], dtype=float), nearest=True)[0])
        index = self.region_group[region]
        group = self.groups[index]
        if group.rigid:
            return index
        s = float(self.to_local(np.array([[point[0], point[1], 0.0]]), index)[0, 1])
        return self._add_group(Group(group.steps, True, group.fold, group.side, s))

    # -- finding regions ---------------------------------------------------------

    def locate(self, points: np.ndarray, nearest: bool = False) -> np.ndarray:
        """Index of the region around each (x, y) point, or -1 outside the board.

        Holes count as part of their region. With `nearest`, points outside the
        board get the closest region instead of -1.
        """
        found = np.full(len(points), -1, dtype=np.int32)
        for index, outline in enumerate(self._outlines):
            low, high = outline.min(axis=0), outline.max(axis=0)
            inside_box = (points >= low).all(axis=1) & (points <= high).all(axis=1)
            candidates = np.flatnonzero((found < 0) & inside_box)
            if len(candidates):
                found[candidates[_inside(points[candidates], outline)]] = index
        if nearest and self._outlines:
            outside = np.flatnonzero(found < 0)
            if len(outside):
                distances = [_distance_to_outline(points[outside], o) for o in self._outlines]
                found[outside] = np.argmin(distances, axis=0)
        return found

    # -- coordinates ---------------------------------------------------------------

    @staticmethod
    def _entry(fold, side) -> np.ndarray:
        """Matrix from unrolled bend coordinates to board coordinates."""
        ax, ay = fold.axis
        start = side * fold.zone_width / 2
        return np.array([
            [ax, -ay, 0.0, fold.center[0] + ay * start],
            [ay, ax, 0.0, fold.center[1] - ax * start],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]])

    def to_local(self, points: np.ndarray, group: int) -> np.ndarray:
        """Board coordinates (x, y, height) to the coordinates stored for a group."""
        g = self.groups[group]
        if g.rigid:
            return points
        entry = self._entry(g.fold, g.side)
        return (points - entry[:3, 3]) @ entry[:3, :3]

    def directions_to_local(self, directions: np.ndarray, group: int) -> np.ndarray:
        """Same as to_local for directions, such as normals."""
        g = self.groups[group]
        return directions if g.rigid else directions @ self._entry(g.fold, g.side)[:3, :3]

    def curl(self, points: np.ndarray, normals: np.ndarray, group: int):
        """Curl the unrolled strip of a bend. Rigid groups come back unchanged."""
        g = self.groups[group]
        if g.rigid:
            return points, normals
        along, s, height = points.T
        turn = s * self.curvatures[group]
        sin, cos = np.sin(turn), np.cos(turn)
        y, z = _arc(s, turn)
        curled = np.column_stack([along, y - height * sin, z + height * cos])
        n_along, n_s, n_up = normals.T
        return curled, np.column_stack([n_along, n_s * cos - n_up * sin, n_s * sin + n_up * cos])

    def to_world(self, points: np.ndarray, normals: np.ndarray, group: int):
        """Final 3D positions and normals of points stored for a group."""
        points, normals = self.curl(points, normals, group)
        matrix = self.matrices[group]
        return points @ matrix[:3, :3].T + matrix[:3, 3], normals @ matrix[:3, :3].T

    # -- angles --------------------------------------------------------------------

    def _angle(self, fold) -> float:
        return fold.angle_radians if self._apply_bend else 0.0

    def _frame(self, steps: tuple, cache: dict) -> np.ndarray:
        """Matrix from board coordinates to where the board is after these folds."""
        if not steps:
            return np.eye(4)
        key = tuple((id(fold), back) for fold, _, back in steps)
        if key not in cache:
            fold, _, back = steps[-1]
            side = -1 if back else 1
            entry = self._entry(fold, side)
            end = side * fold.zone_width
            cache[key] = (self._frame(steps[:-1], cache) @ entry
                          @ _along_arc(end, side * self._angle(fold)) @ np.linalg.inv(entry))
        return cache[key]

    def update(self, apply_bend: bool = True):
        """Read the fold angles and move everything."""
        self._apply_bend = apply_bend
        frames: dict = {}
        groups = list(self.groups)  # a layer being built may add groups meanwhile
        matrices, curvatures = np.empty((len(groups), 4, 4)), np.zeros(len(groups))
        for index, group in enumerate(groups):
            if group.fold is None:
                matrices[index] = self._frame(group.steps, frames)
                continue
            curvature = self._angle(group.fold) / group.fold.zone_width
            entry = self._entry(group.fold, group.side)
            bend = self._frame(group.steps[:-1], frames) @ entry
            if group.rigid:
                matrices[index] = bend @ _along_arc(group.s, group.s * curvature) @ np.linalg.inv(entry)
            else:
                matrices[index], curvatures[index] = bend, curvature
        self.matrices, self.curvatures = matrices, curvatures


def _arc(s, turn):
    """Where the surface is after a distance s along an arc that has turned by `turn`."""
    half = np.sinc(np.asarray(turn) / (2 * np.pi))  # sin(turn/2) / (turn/2), 1 when flat
    return s * np.sinc(np.asarray(turn) / np.pi), s * np.sin(np.asarray(turn) / 2) * half


def _along_arc(s: float, turn: float) -> np.ndarray:
    """Matrix that carries a flat piece starting at s to the same place on the arc."""
    y, z = _arc(s, turn)
    sin, cos = np.sin(turn), np.cos(turn)
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, cos, -sin, y - s * cos],
        [0.0, sin, cos, z - s * sin],
        [0.0, 0.0, 0.0, 1.0]])


def _inside(points: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """Which points are inside a polygon (even-odd rule)."""
    result = np.zeros(len(points), dtype=bool)
    x, y = points[:, 0], points[:, 1]
    for (x1, y1), (x2, y2) in zip(outline, np.roll(outline, -1, axis=0)):
        if y1 == y2:
            continue
        crosses = (y1 > y) != (y2 > y)
        result ^= crosses & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return result


def _distance_to_outline(points: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """Squared distance from each point to the nearest edge of a polygon."""
    best = np.full(len(points), np.inf)
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        edge = b - a
        length = edge @ edge
        t = np.clip((points - a) @ edge / length, 0, 1) if length > 0 else np.zeros(len(points))
        gap = points - (a + t[:, None] * edge)
        best = np.minimum(best, (gap ** 2).sum(axis=1))
    return best
