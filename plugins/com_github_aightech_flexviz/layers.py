"""Builds what the viewer shows: board, traces, pads, component boxes and stiffeners.

Each builder returns a FlatMesh. It depends on the board and on where its folds
are, but not on the fold angles. The 3D models are in model_layer.py.
"""

import math

import numpy as np

try:
    from .flat_mesh import DEFAULT_STRIPS, FlatMesh, in_group, joined, on_board, polygon_normals
    from .geometry import component_to_box, pad_to_polygon
    from .mesh_types import (
        COLOR_BOARD, COLOR_COMPONENT, COLOR_COPPER, COLOR_CUTOUT, COLOR_PAD, COLOR_STIFFENER, get_debug_color,
    )
    from .polygon_ops import signed_area
    from .triangulation import triangulate_polygon, triangulate_with_holes
except ImportError:
    from flat_mesh import DEFAULT_STRIPS, FlatMesh, in_group, joined, on_board, polygon_normals
    from geometry import component_to_box, pad_to_polygon
    from mesh_types import (
        COLOR_BOARD, COLOR_COMPONENT, COLOR_COPPER, COLOR_CUTOUT, COLOR_PAD, COLOR_STIFFENER, get_debug_color,
    )
    from polygon_ops import signed_area
    from triangulation import triangulate_polygon, triangulate_with_holes

TRACE_HEIGHT = 0.05  # mm above the surface, so copper does not flicker through the board
PAD_HEIGHT = 0.08    # above the traces
DRILL_CORNERS = 16


def build_board_layer(board, folding, strips: int = DEFAULT_STRIPS, debug_regions: bool = False) -> FlatMesh:
    """The board itself, with its cutouts."""
    parts = []
    for region, group in zip(folding.regions, folding.region_group):
        color = get_debug_color(region.index) if debug_regions else COLOR_BOARD
        solid = _slab(region.outline, region.holes, 0.0, -board.thickness, color, COLOR_CUTOUT)
        for polygons, colors in solid:
            parts += in_group(polygons, polygon_normals(polygons), colors, folding, group, strips)
    return FlatMesh(parts)


def build_traces_layer(board, folding, strips: int = DEFAULT_STRIPS) -> FlatMesh:
    """Copper traces, as flat ribbons just above the surface."""
    parts = []
    for layer, traces in board.traces.items():
        if not traces:
            continue
        start, end = np.array([t.start for t in traces], float), np.array([t.end for t in traces], float)
        half = np.array([t.width for t in traces], float)[:, None] / 2
        along = end - start
        length = np.linalg.norm(along, axis=1)[:, None]
        dot = length[:, 0] < 1e-10  # a trace without length is drawn as a square
        along = np.where(dot[:, None], (1.0, 0.0), along / np.where(length > 0, length, 1))
        start[dot] -= half[dot] * (1.0, 0.0)
        end[dot] += half[dot] * (1.0, 0.0)
        side = np.column_stack([-along[:, 1], along[:, 0]]) * half
        quads = np.stack([start - side, end - side, end + side, start + side], axis=1)
        parts += _sheet(quads, layer, TRACE_HEIGHT, COLOR_COPPER, board, folding, strips)
    return FlatMesh(parts)


def build_pads_layer(board, folding, strips: int = DEFAULT_STRIPS) -> FlatMesh:
    """Copper pads. Pads that are completely off the board are left out."""
    pads = []
    for pad in board.all_pads:
        outline = np.array([(v[0], v[1]) for v in pad_to_polygon(pad).vertices], float)
        pads.append((pad, outline))
    if not pads:
        return FlatMesh()
    points = np.concatenate([np.vstack([outline, [pad.center]]) for pad, outline in pads])
    is_on_board = folding.locate(points) >= 0
    parts, by_layer, first = [], {}, 0
    for pad, outline in pads:
        last = first + len(outline) + 1
        if is_on_board[first:last].any():
            shape = _ring(outline, pad.center, pad.drill / 2) if pad.drill > 0 else outline[None]
            by_layer.setdefault(pad.layer, []).append(shape)
        first = last
    for layer, shapes in by_layer.items():
        parts += _sheet(joined(shapes), layer, PAD_HEIGHT, COLOR_PAD, board, folding, strips)
    return FlatMesh(parts)


def build_components_layer(board, folding, component_height: float = 2.0) -> FlatMesh:
    """A plain box per component. Parts are rigid: on a bend they stay straight."""
    parts = []
    for component in board.components if folding.regions else []:
        low, high = 0.0, component_height
        if component.layer == "B.Cu":
            low, high = -board.thickness - component_height, -board.thickness
        group = folding.anchor_group(component.center)
        outline = [(v[0], v[1]) for v in component_to_box(component).vertices]
        for polygons, colors in _slab(outline, [], high, low, COLOR_COMPONENT, COLOR_COMPONENT):
            parts += in_group(polygons, polygon_normals(polygons), colors, folding, group)
    return FlatMesh(parts)


def build_stiffeners_layer(board, folding, stiffeners, strips: int = DEFAULT_STRIPS) -> FlatMesh:
    """Stiffeners on the top or the bottom of the board."""
    parts = []
    for stiffener in stiffeners or []:
        if len(stiffener.outline) < 3 or stiffener.thickness <= 0:
            continue
        low = 0.0 if stiffener.side == "top" else -board.thickness - stiffener.thickness
        holes = [hole for hole in stiffener.cutouts or [] if len(hole) >= 3]
        for polygons, colors in _slab(stiffener.outline, holes, low + stiffener.thickness, low,
                                       COLOR_STIFFENER, COLOR_STIFFENER):
            parts += on_board(polygons, colors, folding, strips)
    return FlatMesh(parts)


# -- shapes ------------------------------------------------------------------------------

def _sheet(polygons, layer, height, color, board, folding, strips) -> list:
    """Parts for flat copper at a height above its side of the board."""
    back = layer == "B.Cu"
    polygons = np.dstack([polygons, np.full(polygons.shape[:2], -board.thickness - height if back else height)])
    return on_board(_facing(polygons, up=not back), _paint(color, len(polygons)), folding, strips)


def _slab(outline, holes, top, bottom, color, hole_color) -> list:
    """A plate with holes, as (polygons, colors) for the plate and for the hole walls."""
    outline = _without_repeats(outline)
    holes = [h for h in (_without_repeats(hole) for hole in holes) if len(h) >= 3]
    if len(outline) < 3:
        return []
    if holes:
        indices, corners = triangulate_with_holes(outline, holes)
    else:
        indices, corners = triangulate_polygon(outline), outline
    flat = np.asarray(corners, float)[np.asarray(indices, int).reshape(-1, 3)]

    def at(height):
        return np.dstack([flat, np.full(flat.shape[:2], height)])
    plate = joined([_facing(at(top), True), _facing(at(bottom), False), _walls(outline, top, bottom, True)])
    solid = [(plate, _paint(color, len(plate)))]
    if holes:
        walls = np.concatenate([_walls(hole, top, bottom, False) for hole in holes])
        solid.append((walls, _paint(hole_color, len(walls))))
    return solid


def _without_repeats(polygon) -> list:
    """The polygon without corners that repeat the one before."""
    points = [(float(p[0]), float(p[1])) for p in polygon]
    return [p for i, p in enumerate(points) if math.dist(p, points[i - 1]) > 1e-9]


def _walls(polygon, top, bottom, outwards: bool) -> np.ndarray:
    points = np.asarray(polygon, float)
    if (signed_area(polygon) > 0) != outwards:
        points = points[::-1]
    following = np.roll(points, -1, axis=0)

    def at(xy, height):
        return np.column_stack([xy, np.full(len(xy), height)])
    return np.stack([at(points, top), at(points, bottom), at(following, bottom), at(following, top)], axis=1)


def _ring(outline: np.ndarray, center, radius: float) -> np.ndarray:
    """The area between a convex polygon and a round hole in it, as quads."""
    center = np.asarray(center, float)
    corners = outline - center
    angles = np.unique(np.concatenate([
        np.arctan2(corners[:, 1], corners[:, 0]), np.linspace(-np.pi, np.pi, DRILL_CORNERS, endpoint=False)]))
    ray = np.column_stack([np.cos(angles), np.sin(angles)])
    edges = np.roll(corners, -1, axis=0) - corners
    with np.errstate(divide="ignore", invalid="ignore"):
        # distance to each edge's line along each ray; the nearest one in front is the border
        reach = ((corners[:, 0] * edges[:, 1] - corners[:, 1] * edges[:, 0])
                 / (ray[:, :1] * edges[:, 1] - ray[:, 1:] * edges[:, 0]))
    reach = np.where(reach > 0, reach, np.inf).min(axis=1)
    reach[~np.isfinite(reach)] = radius
    if (reach <= radius).all():
        return np.empty((0, 4, 2))
    outer, inner = center + ray * reach[:, None], center + ray * np.minimum(radius, reach)[:, None]
    return np.stack([inner, outer, np.roll(outer, -1, axis=0), np.roll(inner, -1, axis=0)], axis=1)


def _facing(polygons: np.ndarray, up: bool) -> np.ndarray:
    """Turn flat polygons so that they all face up, or all down."""
    wrong = (polygon_normals(polygons)[:, 2] > 0) != up
    polygons = polygons.copy()
    polygons[wrong] = polygons[wrong][:, ::-1]
    return polygons


def _paint(color, count: int) -> np.ndarray:
    return np.tile(np.array(color, dtype=np.uint8), (count, 1))
