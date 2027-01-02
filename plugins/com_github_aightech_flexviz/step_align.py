"""Finds how far a STEP model is from the WRL model that it stands in for."""

import itertools
import math
import re

try:
    from .step_embed import _STRING
except ImportError:
    from step_embed import _STRING

_POINT = re.compile(rf"#(\d+)\s*=\s*CARTESIAN_POINT\s*\(\s*{_STRING}\s*,\s*\(([^()]*)\)")
_VERTEX = re.compile(rf"VERTEX_POINT\s*\(\s*{_STRING}\s*,\s*#(\d+)")
TOLERANCE = 0.02    # mm, files are rounded differently
SAME_SIZE = 0.05    # mm
ENOUGH = 0.3        # share of corners that have to be on the mesh. STEP files can have more detail
SAMPLES = 200
NOWHERE = (0.0, 0.0, 0.0)


def shift_to_mesh(step_path: str, mesh_vertices) -> tuple:
    """
    How far to move a STEP model so that its corners are on those of a mesh.

    Libraries often hold a model twice, as WRL and as STEP, with different
    origins. The footprint was made for the WRL.

    Args:
        mesh_vertices: Corners of the WRL model in mm

    Returns:
        (x, y, z) in mm. Zero when the model is in the right place already, or
        when the two are not the same shape.
    """
    corners = _corners(step_path)
    if not corners or not len(mesh_vertices):
        return NOWHERE
    sides = [(min(ours), max(ours), min(theirs), max(theirs))
             for ours, theirs in zip(zip(*corners), zip(*mesh_vertices))]
    if all(abs((high - low) - (top - bottom)) < SAME_SIZE for low, high, bottom, top in sides):
        shift = tuple((bottom + top - low - high) / 2 for low, high, bottom, top in sides)
        return shift if max(map(abs, shift)) > TOLERANCE else NOWHERE

    # Round sides reach further than the corners. Look for a shift that lines up two
    # sides, or the middles, and that puts many corners exactly on the mesh.
    cells = {tuple(math.floor(v / TOLERANCE) for v in vertex) for vertex in mesh_vertices}
    sample = corners[::math.ceil(len(corners) / SAMPLES)]

    def share(shift):
        return sum(any(cell in cells for cell in _cells_around(corner, shift)) for corner in sample) / len(sample)

    best = max(itertools.product(*(
        (0.0, (bottom + top - low - high) / 2, bottom - low, top - high) for low, high, bottom, top in sides)), key=share)
    return best if share(best) >= ENOUGH else NOWHERE


def _cells_around(corner, shift):
    near = []
    for value, move in zip(corner, shift):
        cell = math.floor((value + move) / TOLERANCE)
        near.append((cell, cell - 1, cell + 1))
    return itertools.product(*near)


def _corners(step_path: str) -> list:
    try:
        with open(step_path, encoding="utf-8", errors="replace") as file:
            text = file.read()
    except OSError:
        return []
    points = dict(_POINT.findall(text))
    corners = []
    for number in _VERTEX.findall(text):
        try:
            corner = tuple(float(v) for v in points[number].split(","))
        except (KeyError, ValueError):
            continue
        if len(corner) == 3:
            corners.append(corner)
    return corners
