"""Triangles stored flat, once, and folded by their group (see folding.py)."""

import numpy as np

try:
    from .mesh_types import Mesh
except ImportError:
    from mesh_types import Mesh

DEFAULT_STRIPS = 8  # flat strips that approximate one bend
_TOUCHING = 1e-7    # mm; corners closer than this to a cutting line are on it
_MIN_AREA = 1e-10   # mm²; smaller pieces are left out


class FlatMesh:
    """Coloured triangles in the coordinates of their groups, sorted by group.

    Every three rows of `points`, `normals` and `colors` make a triangle.
    """

    def __init__(self, parts=()):
        """
        Args:
            parts: (points, normals, colors, group) tuples. The arrays have the
                shape (triangles, 3 corners, 3) and the group's coordinates.
        """
        parts = sorted((p for p in parts if len(p[0])), key=lambda p: p[3])

        def column_of(column, dtype):
            arrays = [np.asarray(p[column], dtype=dtype).reshape(-1, 3) for p in parts]
            return np.concatenate(arrays) if arrays else np.empty((0, 3), dtype=dtype)

        self.points = column_of(0, np.float32)
        self.normals = column_of(1, np.float32)
        self.colors = column_of(2, np.uint8)
        self.ranges = []  # (group, first row, number of rows)
        start = 0
        for points, _, _, group in parts:
            count = 3 * len(points)
            if self.ranges and self.ranges[-1][0] == group:
                self.ranges[-1] = (group, self.ranges[-1][1], self.ranges[-1][2] + count)
            else:
                self.ranges.append((group, start, count))
            start += count

    @property
    def triangle_count(self) -> int:
        return len(self.points) // 3

    def world(self, folding):
        """Folded positions and normals of all corners."""
        points, normals = np.empty((len(self.points), 3)), np.empty((len(self.points), 3))
        for group, start, count in self.ranges:
            rows = slice(start, start + count)
            points[rows], normals[rows] = folding.to_world(
                self.points[rows].astype(float), self.normals[rows].astype(float), group)
        return points, normals


def merged_mesh(layers) -> Mesh:
    """One folded mesh of several (layer, folding) pairs, for export."""
    layers = [(layer, folding) for layer, folding in layers if layer.triangle_count]
    if not layers:
        return Mesh()
    points = np.concatenate([layer.world(folding)[0] for layer, folding in layers])
    colors = np.concatenate([layer.colors[::3] for layer, _ in layers])
    corners, faces = np.unique(points.round(6), axis=0, return_inverse=True)
    mesh = Mesh(vertices=[tuple(v) for v in corners.tolist()], faces=faces.reshape(-1, 3).tolist(),
                normals=[tuple(n) for n in polygon_normals(points.reshape(-1, 3, 3)).tolist()],
                colors=[tuple(c) for c in colors.tolist()])
    return mesh


def polygon_normals(polygons: np.ndarray) -> np.ndarray:
    """Unit normal of each flat polygon, or +Z when it has no area."""
    normals = _area_vectors(polygons)
    length = np.linalg.norm(normals, axis=1)
    flat = length < 1e-12
    normals[flat], length[flat] = (0, 0, 1), 1
    return normals / length[:, None]


def _area_vectors(polygons: np.ndarray) -> np.ndarray:
    """Normals as long as twice the area of the polygons."""
    spokes = polygons[:, 1:] - polygons[:, :1]
    return np.cross(spokes[:, :-1], spokes[:, 1:]).sum(axis=1)


def joined(groups: list) -> np.ndarray:
    """One array of polygons that may have different numbers of corners.

    Short ones repeat their last corner, which changes neither their shape nor
    the result of a cut.
    """
    corners = max(p.shape[1] for p in groups)
    return np.concatenate([
        np.concatenate([p, np.repeat(p[:, -1:], corners - p.shape[1], axis=1)], axis=1) for p in groups])


def cut(polygons: np.ndarray, source: np.ndarray, distance: np.ndarray):
    """Cut flat convex polygons along a line.

    Args:
        polygons: Shape (n, corners, 3)
        source: One value per polygon, copied to its pieces
        distance: Signed distance of every corner from the line, shape (n, corners)

    Returns:
        (polygons below, their source, polygons above, their source)
    """
    distance = np.where(np.abs(distance) < _TOUCHING, 0.0, distance)
    below, above = (distance <= 0).all(axis=1), (distance >= 0).all(axis=1)
    above &= ~below
    crossed = ~(below | above)
    if not crossed.any():
        return polygons[below], source[below], polygons[above], source[above]
    kept = source[crossed]
    low, high = (_clip(polygons[crossed], sign * distance[crossed]) for sign in (-1, 1))
    return (joined([polygons[below], low]), np.concatenate([source[below], kept]),
            joined([polygons[above], high]), np.concatenate([source[above], kept]))


def _clip(polygons: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """The part of each polygon where the distance is not negative."""
    following, next_distance = np.roll(polygons, -1, axis=1), np.roll(distance, -1, axis=1)
    crosses = distance * next_distance < 0
    t = np.where(crosses, distance / np.where(crosses, distance - next_distance, 1), 0)
    crossing = polygons + t[:, :, None] * (following - polygons)
    n, corners = distance.shape
    points = np.stack([polygons, crossing], axis=2).reshape(n, 2 * corners, 3)
    used = np.stack([distance >= 0, crosses], axis=2).reshape(n, 2 * corners)
    order = np.argsort(~used, axis=1, kind="stable")  # used corners first, in their order
    count = used.sum(axis=1)
    column = np.minimum(np.arange(count.max()), count[:, None] - 1)
    return points[np.arange(n)[:, None], np.take_along_axis(order, column, axis=1)]


def on_board(polygons: np.ndarray, colors: np.ndarray, folding, strips: int = DEFAULT_STRIPS) -> list:
    """Fit convex polygons in board coordinates to the folded surface.

    They are cut at the borders of the bends, so every piece belongs to exactly
    one region.

    Returns:
        Parts for FlatMesh
    """
    if not len(polygons) or not folding.regions:
        return []
    normals = polygon_normals(polygons)
    source = np.arange(len(polygons))
    for fold, low, high in folding.bends:
        corners = polygons[:, :, :2]
        near = (corners.max(axis=1) >= low).all(axis=1) & (corners.min(axis=1) <= high).all(axis=1)
        if not near.any():
            continue
        done, done_source = [polygons[~near]], [source[~near]]
        rest, rest_source = polygons[near], source[near]
        for border in (-fold.zone_width / 2, fold.zone_width / 2):
            distance = (rest[:, :, :2] - fold.center) @ (-fold.axis[1], fold.axis[0]) - border
            below, below_source, rest, rest_source = cut(rest, rest_source, distance)
            done.append(below)
            done_source.append(below_source)
        polygons = joined(done + [rest])
        source = np.concatenate(done_source + [rest_source])

    regions = folding.locate(polygons[:, :, :2].mean(axis=1), nearest=True)
    groups = np.asarray(folding.region_group)[regions]
    parts = []
    for group in np.unique(groups):
        mine = groups == group
        parts += in_group(polygons[mine], normals[source[mine]], colors[source[mine]], folding, group, strips)
    return parts


def in_group(polygons, normals, colors, folding, group, strips: int = DEFAULT_STRIPS) -> list:
    """Parts for FlatMesh from convex polygons in board coordinates that all belong to one group."""
    group = int(group)
    info = folding.groups[group]
    source = np.arange(len(polygons))
    if not info.rigid:
        polygons = folding.to_local(polygons.reshape(-1, 3), group).reshape(polygons.shape)
        normals = folding.directions_to_local(normals, group)
        done, done_source = [], []
        for border in np.linspace(0, info.fold.zone_width, strips + 1)[1:-1]:
            below, below_source, polygons, source = cut(polygons, source, info.side * polygons[:, :, 1] - border)
            done.append(below)
            done_source.append(below_source)
        polygons, source = joined(done + [polygons]), np.concatenate(done_source + [source])

    n, corners, _ = polygons.shape
    fan = np.column_stack([np.zeros(corners - 2, int), np.arange(1, corners - 1), np.arange(2, corners)])
    triangles = polygons[:, fan].reshape(-1, 3, 3)
    source = np.repeat(source, corners - 2)
    real = np.linalg.norm(_area_vectors(triangles), axis=1) > 2 * _MIN_AREA
    triangles, source = triangles[real], source[real]
    return [(triangles, np.repeat(normals[source], 3, axis=0), np.repeat(colors[source], 3, axis=0), group)]
