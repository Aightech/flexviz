"""Puts the layers on the graphics card once, and moves them by matrix.

A fold angle change sends new matrices and the strip of the changed bend, never
the whole layer. Uses only OpenGL 1.5, which every system that runs KiCad has,
and plain memory instead of buffers on OpenGL 1.1 (Windows remote desktop).
"""

import ctypes

import numpy as np
from OpenGL.GL import *  # noqa: F403

VERTEX = np.dtype([("point", "<f4", 3), ("normal", "<f4", 3), ("color", "u1", 4)])


class VertexData:
    """Vertices in a graphics card buffer, or in memory when there are no buffers."""

    def __init__(self, points, normals, colors, use_buffer: bool):
        self.vertices = np.empty(len(points), dtype=VERTEX)
        self.vertices["point"], self.vertices["normal"] = points, normals
        self.vertices["color"][:, :3], self.vertices["color"][:, 3] = colors, 255
        self.buffer = None
        if use_buffer and len(points):
            self.buffer = int(glGenBuffers(1))
            glBindBuffer(GL_ARRAY_BUFFER, self.buffer)
            glBufferData(GL_ARRAY_BUFFER, self.vertices.nbytes, self.vertices, GL_STATIC_DRAW)
            glBindBuffer(GL_ARRAY_BUFFER, 0)

    def replace(self, start: int, points, normals):
        """Change vertices from `start` on. Their colours stay."""
        part = self.vertices[start:start + len(points)]
        part["point"], part["normal"] = points, normals
        if self.buffer is not None:
            glBindBuffer(GL_ARRAY_BUFFER, self.buffer)
            glBufferSubData(GL_ARRAY_BUFFER, start * VERTEX.itemsize, part.nbytes, part)
            glBindBuffer(GL_ARRAY_BUFFER, 0)

    def bind(self, shaded: bool):
        """Use these vertices for the next draw calls."""
        base = 0
        if self.buffer is not None:
            glBindBuffer(GL_ARRAY_BUFFER, self.buffer)
        else:
            base = self.vertices.ctypes.data
        size = VERTEX.itemsize
        glEnableClientState(GL_VERTEX_ARRAY)
        glVertexPointer(3, GL_FLOAT, size, ctypes.c_void_p(base))
        if shaded:
            glEnableClientState(GL_NORMAL_ARRAY)
            glNormalPointer(GL_FLOAT, size, ctypes.c_void_p(base + VERTEX.fields["normal"][1]))
            glEnableClientState(GL_COLOR_ARRAY)
            glColorPointer(4, GL_UNSIGNED_BYTE, size, ctypes.c_void_p(base + VERTEX.fields["color"][1]))

    @staticmethod
    def unbind():
        for array in (GL_COLOR_ARRAY, GL_NORMAL_ARRAY, GL_VERTEX_ARRAY):
            glDisableClientState(array)
        if glBindBuffer:
            glBindBuffer(GL_ARRAY_BUFFER, 0)

    def delete(self):
        if self.buffer is not None:
            glDeleteBuffers(1, [self.buffer])
            self.buffer = None


class FoldedLayer:
    """Draws a FlatMesh."""

    def __init__(self, mesh, folding, use_buffer: bool):
        self.mesh = mesh
        self.data = VertexData(mesh.points, mesh.normals, mesh.colors, use_buffer)
        self._curled: dict = {}  # bend -> curvature its strip has now
        self._draws: list = []
        self.fold(folding)

    def fold(self, folding):
        """Follow the fold angles."""
        for group, start, count in self.mesh.ranges:
            if folding.groups[group].rigid or self._curled.get(group, 0.0) == folding.curvatures[group]:
                continue
            rows = slice(start, start + count)
            self.data.replace(start, *folding.curl(self.mesh.points[rows], self.mesh.normals[rows], group))
            self._curled[group] = folding.curvatures[group]
        self._draws = [(_for_opengl(folding.matrices[group]), start, count) for group, start, count in self.mesh.ranges]

    def draw(self, shaded: bool = True):
        if not self._draws:
            return
        self.data.bind(shaded)
        for matrix, start, count in self._draws:
            glPushMatrix()
            glMultMatrixf(matrix)
            glDrawArrays(GL_TRIANGLES, start, count)
            glPopMatrix()
        self.data.unbind()

    def delete(self):
        self.data.delete()


class PlacedModels:
    """Draws a ModelLayer: each model is stored once and drawn at all its places."""

    def __init__(self, layer, folding, use_buffer: bool):
        self.layer = layer
        shapes = layer.shapes
        self._starts = np.cumsum([0] + [len(s.points) for s in shapes])

        def joined(name, dtype):
            return np.concatenate([np.empty((0, 3), dtype)] + [getattr(s, name) for s in shapes])
        self.data = VertexData(joined("points", "f4"), joined("normals", "f4"), joined("colors", "u1"), use_buffer)
        self._draws: list = []
        self.fold(folding)

    def fold(self, folding):
        """Follow the fold angles."""
        self._draws = []
        for placement in self.layer.placements:
            matrix = folding.matrices[placement.group] @ placement.matrix
            start, end = self._starts[placement.shape:placement.shape + 2]
            self._draws.append((_for_opengl(matrix), int(start), int(end - start),
                                np.linalg.det(placement.matrix[:3, :3]) < 0))

    def draw(self, shaded: bool = True):
        if not self._draws:
            return
        self.data.bind(shaded)
        for matrix, start, count, mirrored in self._draws:
            # The view mirrors Y, so unmirrored triangles turn clockwise on screen
            glFrontFace(GL_CCW if mirrored else GL_CW)
            glPushMatrix()
            glMultMatrixf(matrix)
            glDrawArrays(GL_TRIANGLES, start, count)
            glPopMatrix()
        glFrontFace(GL_CW)
        self.data.unbind()

    def delete(self):
        self.data.delete()


def _for_opengl(matrix: np.ndarray) -> np.ndarray:
    """A matrix in the column order of OpenGL."""
    return np.ascontiguousarray(matrix.T, dtype=np.float32)
