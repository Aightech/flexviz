"""Uses the 3D models that KiCad has already converted to triangles.

KiCad's 3D viewer stores every model it loads in its cache folder:

- `3d/<hash>.3dc`: the triangles, colours and smooth normals of a model file.
  The name is a hash of the file's content.
- `embed/kicad_embedded_<checksum>.<ext>`: unpacked copies of files that are
  embedded in boards.

Reading these is much faster than converting a STEP file again, needs no STEP
library, and shows the same model as KiCad. The format is not documented. It
follows `3d-viewer/3d_cache` in KiCad's source, and a file that does not look as
expected is ignored.
"""

import glob
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Optional

import numpy as np

try:
    from .flat_mesh import polygon_normals
except ImportError:
    from flat_mesh import polygon_normals

HASH_SEED = 0xA1B2C3D4
HASH_BLOCK = 4096
CONVERT_TIMEOUT = 60    # seconds
CONVERT_MEMORY = 12     # GB of address space, on Linux
PICTURE_SIZE = "200"    # pixels; KiCad 10.0 runs out of memory on very small pictures (16)


def cache_folders() -> list:
    """Cache folder of each KiCad version on this computer, newest first."""
    if os.environ.get("KICAD_CACHE_HOME"):
        base = os.path.join(os.environ["KICAD_CACHE_HOME"], "kicad")
    elif sys.platform == "win32":
        base = os.path.join(os.environ.get("LOCALAPPDATA", ""), "kicad")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Caches/kicad")
    else:
        base = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "kicad")
    versions = [f for f in glob.glob(os.path.join(glob.escape(base), "*")) if re.fullmatch(r"\d+\.\d+", os.path.basename(f))]
    return sorted(versions, key=lambda f: [int(n) for n in os.path.basename(f).split(".")], reverse=True)


def find_embedded(checksum: str, extension: str) -> Optional[str]:
    """KiCad's unpacked copy of a file embedded in a board."""
    if not re.fullmatch(r"[0-9A-Fa-f]+", checksum or ""):
        return None
    for folder in cache_folders():
        path = os.path.join(folder, "embed", f"kicad_embedded_{checksum}{extension}")
        if os.path.isfile(path):
            return path
    return None


def converted_model(path: str):
    """(points, normals, colors) of a model file from KiCad's cache, or None."""
    folders = [f for f in (os.path.join(c, "3d") for c in cache_folders()) if os.path.isdir(f)]
    if not folders or not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        name = cache_name(f.read()) + ".3dc"
    for folder in folders:
        candidate = os.path.join(folder, name)
        if os.path.isfile(candidate):
            shape = read_3dc(candidate)
            if shape is not None:
                return shape
    return None


# -- asking KiCad to convert models --------------------------------------------------------

def find_kicad_cli() -> Optional[str]:
    """KiCad's command line program, or None."""
    name = "kicad-cli.exe" if sys.platform == "win32" else "kicad-cli"
    beside_python = os.path.join(os.path.dirname(os.path.realpath(sys.executable)), name)
    places = [beside_python, shutil.which("kicad-cli"), "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli"]
    if sys.platform == "win32":
        places += sorted(glob.glob(r"C:\Program Files\KiCad\*\bin\kicad-cli.exe"), reverse=True)
    return next((p for p in places if p and os.path.isfile(p)), None)


def convert_with_kicad(model_files: list) -> bool:
    """Let KiCad load models, which fills its cache. Needs KiCad 9 or newer.

    KiCad converts models while it draws a picture of a board. So it gets a
    temporary board with one part per model, and the tiny picture is thrown away.
    """
    with tempfile.TemporaryDirectory() as folder:
        board = os.path.join(folder, "models.kicad_pcb")
        with open(board, "w", encoding="utf-8") as f:
            f.write(_board_with_models(model_files))
        return bool(model_files) and load_in_kicad(board)


def load_in_kicad(pcb_file: str) -> bool:
    """Let KiCad load a saved board, which also unpacks the files embedded in it."""
    program = find_kicad_cli()
    if not program or not pcb_file or not os.path.isfile(pcb_file):
        return False
    with tempfile.TemporaryDirectory() as folder:
        command = [program, "pcb", "render", "--quality", "basic", "--width", PICTURE_SIZE, "--height", PICTURE_SIZE,
                   "--output", os.path.join(folder, "unused.png"), pcb_file]
        try:
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            return False
        try:
            if sys.platform == "linux":
                import resource
                limit = CONVERT_MEMORY * 1024 ** 3
                resource.prlimit(process.pid, resource.RLIMIT_AS, (limit, limit))
            return process.wait(CONVERT_TIMEOUT) == 0
        except (OSError, subprocess.TimeoutExpired):
            return False
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def _board_with_models(model_files: list) -> str:
    """A board with one part per model file."""
    def quoted(text):
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    parts = [f"""(footprint "m" (layer "F.Cu") (at 0 0) (attr smd)
  (model {quoted(path)} (offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0))))""" for path in model_files]
    return """(kicad_pcb (version 20240108) (generator "flexviz") (general (thickness 1.6)) (paper "A4")
(layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
(gr_rect (start -5 -5) (end 5 5) (stroke (width 0.1) (type solid)) (fill none) (layer "Edge.Cuts"))
""" + "\n".join(parts) + ")\n"


# -- names of cache files -------------------------------------------------------------------

def cache_name(data: bytes) -> str:
    """Name of the cache file for a model with this content.

    KiCad reads the model in blocks and always hashes the whole block. The last
    block therefore ends with what was left there from the one before.
    """
    end = len(data) % HASH_BLOCK
    if end:
        before = data[-end - HASH_BLOCK:-end] if len(data) > HASH_BLOCK else bytes(HASH_BLOCK)
        data += before[end:]
    return "%016X%016X" % murmur3_128(data, HASH_SEED)


def murmur3_128(data: bytes, seed: int) -> tuple:
    """MurmurHash3 x64 128, by Austin Appleby (public domain)."""
    mask = 0xFFFFFFFFFFFFFFFF
    c1, c2 = 0x87C37B91114253D5, 0x4CF5AD432745937F
    h1 = h2 = seed
    whole = len(data) // 16 * 16
    for k1, k2 in struct.iter_unpack("<QQ", data[:whole]):
        k1 = k1 * c1 & mask
        h1 ^= ((k1 << 31 | k1 >> 33) & mask) * c2 & mask
        h1 = ((h1 << 27 | h1 >> 37) + h2 & mask) * 5 + 0x52DCE729 & mask
        k2 = k2 * c2 & mask
        h2 ^= ((k2 << 33 | k2 >> 31) & mask) * c1 & mask
        h2 = ((h2 << 31 | h2 >> 33) + h1 & mask) * 5 + 0x38495AB5 & mask
    if len(data) > whole:
        k1, k2 = struct.unpack("<QQ", data[whole:].ljust(16, b"\0"))
        k2 = k2 * c2 & mask
        h2 ^= ((k2 << 33 | k2 >> 31) & mask) * c1 & mask
        k1 = k1 * c1 & mask
        h1 ^= ((k1 << 31 | k1 >> 33) & mask) * c2 & mask

    def mix(k):
        k = (k ^ k >> 33) * 0xFF51AFD7ED558CCD & mask
        k = (k ^ k >> 33) * 0xC4CEB9FE1A85EC53 & mask
        return k ^ k >> 33
    h1, h2 = h1 ^ len(data), h2 ^ len(data)
    h1 = h1 + h2 & mask
    h2 = h2 + h1 & mask
    h1, h2 = mix(h1), mix(h2)
    h1 = h1 + h2 & mask
    return h1, h2 + h1 & mask


# -- reading cache files -----------------------------------------------------------------------

def read_3dc(path: str):
    """Triangles of a KiCad cache file.

    Returns:
        (points, normals, colors) with three rows per triangle, or None when
        the file cannot be used
    """
    try:
        with open(path, "rb") as f:
            shapes = _CacheReader(f.read()).read()
    except (OSError, ValueError, KeyError, IndexError, struct.error):
        return None
    if not shapes:
        return None
    return tuple(np.concatenate(column) for column in zip(*shapes))


class _CacheReader:
    """Reads the tree of transforms, shapes and appearances."""

    def __init__(self, data: bytes):
        self.data = data
        self.at = 0
        self.named: dict = {}  # nodes by name, because later ones can refer to them
        self.shapes: list = []

    def read(self) -> list:
        header = re.match(rb"\(VERSION:2\)\([^)]*\)", self.data)
        if not header:
            raise ValueError("not a KiCad model cache")
        self.at = header.end()
        self._transform(self._tag("TXFM"), np.eye(4))
        return self.shapes

    def _tag(self, kind: str) -> str:
        end = self.data.index(b"]", self.at)
        name = self.data[self.at + 1:end].decode("ascii")
        if self.data[self.at:self.at + 1] != b"[" or name.split("_")[0] != kind:
            raise ValueError(f"expected {kind} at {self.at}")
        self.at = end + 1
        return name

    def _take(self, code: str) -> tuple:
        values = struct.unpack_from("<" + code, self.data, self.at)
        self.at += struct.calcsize("<" + code)
        return values

    def _array(self, dtype: str, width: int) -> np.ndarray:
        count, = self._take("Q")
        values = np.frombuffer(self.data, dtype, count * width, self.at)
        self.at += values.nbytes
        return values.reshape(-1, width)

    def _transform(self, name: str, parent: np.ndarray):
        start = self.at
        center, move, axis, (turn,) = (np.array(self._take(c)) for c in ("3d", "3d", "3d", "d"))
        scale, scale_axis, (scale_turn,) = (np.array(self._take(c)) for c in ("3d", "3d", "d"))
        children, other_children, shapes, other_shapes = self._take("4Q")
        # The order is the one of a VRML Transform node
        matrix = (parent @ _moved(center + move) @ _turned(axis, turn) @ _turned(scale_axis, scale_turn)
                  @ np.diag([*scale, 1]) @ _turned(scale_axis, -scale_turn) @ _moved(-center))
        self.named[name] = (self._transform, start)
        for _ in range(children):
            self._transform(self._tag("TXFM"), matrix)
        for _ in range(other_children):
            self._again(self._tag("TXFM"), matrix)
        for _ in range(shapes):
            self._shape(self._tag("SHAPE"), matrix)
        for _ in range(other_shapes):
            self._again(self._tag("SHAPE"), matrix)

    def _again(self, name: str, matrix: np.ndarray):
        """Read an earlier node once more, in another place."""
        read, start = self.named[name]
        back, self.at = self.at, start
        read(name, matrix)
        self.at = back

    def _shape(self, name: str, matrix: np.ndarray):
        self.named[name] = (self._shape, self.at)
        look, other_look, faces, other_faces = self._take("4?")
        color = np.array([180, 180, 180], dtype=np.uint8)
        if look:
            key = self._tag("APP")
            self.named[key] = np.clip(np.array(self._take("14f")[5:8]) * 255 + 0.5, 0, 255).astype(np.uint8)
            color = self.named[key]
        elif other_look:
            color = self.named[self._tag("APP")]
        if faces:
            key = self._tag("FACE")
            self.named[key] = self._faces()
        elif other_faces:
            key = self._tag("FACE")
        else:
            return
        corners, normals = self.named[key]
        points = corners @ matrix[:3, :3].T + matrix[:3, 3]
        if normals is None:
            normals = np.repeat(polygon_normals(points.reshape(-1, 3, 3)), 3, axis=0)
        else:
            normals = normals @ np.linalg.inv(matrix[:3, :3])
            length = np.linalg.norm(normals, axis=1)
            normals = normals / np.where(length > 0, length, 1)[:, None]
        self.shapes.append((points.astype(np.float32), normals.astype(np.float32),
                            np.tile(color, (len(points), 1))))

    def _faces(self) -> tuple:
        """Corners of the triangles, and their normals or None."""
        own, other, indexed, norms, other_norms, colors, other_colors = self._take("7?")

        def coordinates(kind, is_own, is_other):
            if is_own:
                key = self._tag(kind)
                self.named[key] = self._array("<f8", 3)
                return self.named[key]
            return self.named[self._tag(kind)] if is_other else None
        points = coordinates("COORD", own, other)
        if indexed:
            self._tag("COORDIDX")
            index = self._array("<i4", 1)[:, 0]
        normals = coordinates("NORM", norms, other_norms)
        if colors or other_colors:  # colours per corner: KiCad's own converters do not write them
            key = self._tag("COLOR")
            if colors:
                self.named[key] = self._array("<f4", 3)
        if not indexed or len(index) % 3 or index.min() < 0:
            raise ValueError("faces without triangles")
        return points[index], None if normals is None else normals[index]


def _moved(by) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3] = by
    return matrix


def _turned(axis, angle) -> np.ndarray:
    matrix = np.eye(4)
    length = np.linalg.norm(axis)
    if length > 0 and angle:
        x, y, z = np.asarray(axis) / length
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        matrix[:3, :3] += np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    return matrix
