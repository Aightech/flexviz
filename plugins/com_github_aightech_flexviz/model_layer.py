"""The 3D models of the components.

Every model file is stored once, however often it is used. Each use is only a
matrix, like in KiCad's own 3D viewer.
"""

import hashlib
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    from .flat_mesh import polygon_normals
    from .kicad_models import convert_with_kicad, converted_model, load_in_kicad
    from .mesh_types import COLOR_MODEL_3D
    from .model_loader import expand_kicad_vars, load_model
except ImportError:
    from flat_mesh import polygon_normals
    from kicad_models import convert_with_kicad, converted_model, load_in_kicad
    from mesh_types import COLOR_MODEL_3D
    from model_loader import expand_kicad_vars, load_model

CACHE_FORMAT = 1       # change this when the content of the cache files changes
CACHE_DAYS = 90        # files not used for this long are deleted


@dataclass
class ModelShape:
    """Triangles of one model file, in its own coordinates (mm, Y up)."""
    points: np.ndarray   # three rows per triangle
    normals: np.ndarray
    colors: np.ndarray

    @property
    def triangle_count(self) -> int:
        return len(self.points) // 3


@dataclass
class Placement:
    """One use of a model."""
    shape: int           # index in ModelLayer.shapes
    matrix: np.ndarray   # 4x4, to board coordinates
    group: int           # of the folding


class ModelLayer:
    """All 3D models of a board."""

    def __init__(self, shapes=(), placements=()):
        self.shapes = list(shapes)
        self.placements = list(placements)

    @property
    def triangle_count(self) -> int:
        return sum(self.shapes[p.shape].triangle_count for p in self.placements)

    def world(self, folding):
        """Folded positions and normals of all corners."""
        points, normals = [np.empty((0, 3))], [np.empty((0, 3))]
        for placement in self.placements:
            shape = self.shapes[placement.shape]
            matrix = folding.matrices[placement.group] @ placement.matrix
            corners = shape.points @ matrix[:3, :3].T + matrix[:3, 3]
            turned = shape.normals @ np.linalg.inv(matrix[:3, :3])
            length = np.linalg.norm(turned, axis=1)
            if np.linalg.det(matrix[:3, :3]) < 0:  # keep the corners counter-clockwise
                corners, turned = corners[::-1], turned[::-1]
            points.append(corners)
            normals.append(turned / np.where(length > 0, length, 1)[:, None])
        return np.concatenate(points), np.concatenate(normals)

    @property
    def colors(self) -> np.ndarray:
        """Colour of each corner, in the order of world()."""
        return np.concatenate([np.empty((0, 3), np.uint8)] + [
            self.shapes[p.shape].colors[::-1 if np.linalg.det(p.matrix[:3, :3]) < 0 else 1] for p in self.placements])


def model_matrix(component, model, thickness: float) -> np.ndarray:
    """Matrix from a model's coordinates to board coordinates, as in KiCad.

    KiCad places models in a frame with Y up. The board has Y down, so Y is
    mirrored at the end.
    """
    back = component.layer == "B.Cu"
    x, y = component.center
    matrix = _move(x, -y, -thickness if back else 0.0) @ _turn(2, component.angle)
    if back:
        matrix = matrix @ np.diag([1.0, -1.0, -1.0, 1.0])
    matrix = matrix @ _move(*model.offset)
    for axis in (2, 1, 0):
        matrix = matrix @ _turn(axis, -model.rotate[axis])
    return np.diag([1.0, -1.0, 1.0, 1.0]) @ matrix @ np.diag([*model.scale, 1.0])


def _move(x, y, z) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3] = x, y, z
    return matrix


def _turn(axis: int, degrees: float) -> np.ndarray:
    matrix = np.eye(4)
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    a, b = (axis + 1) % 3, (axis + 2) % 3
    matrix[a, a], matrix[a, b], matrix[b, a], matrix[b, b] = cos, -sin, sin, cos
    return matrix


def build_models_layer(board, folding, pcb_dir: str = None, pcb=None, pcb_file: str = None,
                       on_progress=None, shapes: "ModelShapes" = None) -> ModelLayer:
    """Load and place the 3D models.

    Args:
        pcb_dir: Folder of the board, for relative model paths
        pcb: KiCadPCB, for models embedded in the board
        pcb_file: Saved board, for embedded models that only KiCad can unpack
        on_progress: Called with a text that describes what is happening
        shapes: Models loaded earlier
    """
    shapes = shapes or ModelShapes()
    report = on_progress or (lambda text: None)
    wanted = [(component, model) for component in board.components if folding.regions
              for model in component.models or [] if not model.hide]

    files: dict = {}   # model path as written in the board -> file
    loaded: dict = {}  # the same -> ModelShape or None
    for path in dict.fromkeys(model.path for _, model in wanted):
        report(f"Loading 3D models: {len(loaded) + 1}")
        files[path] = expand_kicad_vars(path, pcb_dir, pcb)
        loaded[path] = shapes.get(files[path]) if files[path] else None
        time.sleep(0)  # let the window react

    locked = [path for path in files if not files[path] and path.startswith("kicad-embed://")]
    if locked and pcb_file:
        report("Loading 3D models: waiting for KiCad to unpack them")
        load_in_kicad(pcb_file)
        for path in locked:
            files[path] = expand_kicad_vars(path, pcb_dir, pcb)
            loaded[path] = shapes.get(files[path]) if files[path] else None

    missing = [path for path in files if files[path] and not loaded[path]]
    if missing:
        report(f"Loading 3D models: waiting for KiCad to convert {len(missing)}")
        if convert_with_kicad([files[path] for path in missing]):
            shapes.forget_missing()
            loaded.update({path: shapes.get(files[path]) for path in missing})

    order = {path: i for i, path in enumerate(p for p, shape in loaded.items() if shape)}
    placements = [Placement(order[model.path], model_matrix(component, model, board.thickness),
                            folding.anchor_group(component.center))
                  for component, model in wanted if model.path in order]
    report(f"3D models: {len(placements)} of {len(wanted)} shown")
    return ModelLayer([loaded[path] for path in order], placements)


# -- loading ----------------------------------------------------------------------------------

def cache_folder() -> str:
    """Folder for models that were converted before."""
    if os.environ.get("FLEXVIZ_CACHE_DIR"):
        return os.environ["FLEXVIZ_CACHE_DIR"]
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "flexviz", "models")


class ModelShapes:
    """Loads model files, and remembers them in memory and on disk."""

    def __init__(self):
        self._loaded: dict = {}

    def forget_missing(self):
        """Try again the files that could not be loaded."""
        self._loaded = {path: shape for path, shape in self._loaded.items() if shape}

    def get(self, path: str) -> Optional[ModelShape]:
        """The model in a file, or None when it cannot be loaded."""
        if path not in self._loaded:
            self._loaded[path] = self._load(path)
        return self._loaded[path]

    def _load(self, path: str) -> Optional[ModelShape]:
        entry = _cache_file(path)
        shape = _read_cache(entry)
        if shape is None:
            arrays = converted_model(path)
            shape = ModelShape(*arrays) if arrays else _convert(path)
            if shape is not None:
                _write_cache(entry, shape)
        return shape


def _convert(path: str) -> Optional[ModelShape]:
    """Convert a model here, for files that KiCad has not converted."""
    loaded = load_model(path)
    if not loaded or not loaded.mesh.faces:
        return None
    mesh = loaded.mesh
    triangles, colors = [], []
    for i, face in enumerate(mesh.faces):
        color = mesh.colors[i] if i < len(mesh.colors) else COLOR_MODEL_3D
        for j in range(1, len(face) - 1):
            triangles.append((face[0], face[j], face[j + 1]))
            colors.append(color)
    if not triangles:
        return None
    corners = np.asarray(mesh.vertices, dtype=np.float32)[np.asarray(triangles)]
    return ModelShape(corners.reshape(-1, 3),
                      np.repeat(polygon_normals(corners.astype(float)), 3, axis=0).astype(np.float32),
                      np.repeat(np.asarray(colors, dtype=np.uint8), 3, axis=0))


def _cache_file(path: str) -> Optional[str]:
    """Cache file for a model. Its name changes when the model does."""
    try:
        info = os.stat(path)
    except OSError:  # a missing STEP file can still have a WRL file beside it
        return None
    key = f"{CACHE_FORMAT}|{os.path.abspath(path)}|{info.st_size}|{info.st_mtime_ns}"
    return os.path.join(cache_folder(), hashlib.sha1(key.encode("utf-8", "surrogateescape")).hexdigest() + ".npz")


def _read_cache(entry: Optional[str]) -> Optional[ModelShape]:
    if not entry or not os.path.isfile(entry):
        return None
    try:
        with np.load(entry, allow_pickle=False) as data:
            shape = ModelShape(data["points"], data["normals"], data["colors"])
        os.utime(entry)
    except Exception:  # damaged: np.load raises many kinds of errors
        return None
    return shape if len(shape.points) == len(shape.normals) == len(shape.colors) else None


def _write_cache(entry: Optional[str], shape: ModelShape):
    """Store a model. The cache only saves time, so problems are ignored."""
    if not entry:
        return
    temporary = f"{entry}.{os.getpid()}.tmp"
    try:
        os.makedirs(os.path.dirname(entry), exist_ok=True)
        with open(temporary, "wb") as f:
            np.savez(f, points=shape.points, normals=shape.normals, colors=shape.colors)
        os.replace(temporary, entry)
        _delete_old(os.path.dirname(entry))
    except OSError:
        pass


def _delete_old(folder: str):
    limit = time.time() - CACHE_DAYS * 86400
    for item in os.scandir(folder):
        if item.name.endswith((".npz", ".tmp")) and item.stat().st_mtime < limit:
            os.remove(item.path)
