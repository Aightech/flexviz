"""OpenGL canvas that draws the board layers, and the check that PyOpenGL is installed."""

import math
import sys

import wx
import wx.glcanvas as glcanvas

# Check for PyOpenGL and provide helpful error message if missing
try:
    from OpenGL.GL import *
    from OpenGL.GLU import *
    OPENGL_AVAILABLE = True
except ImportError:
    OPENGL_AVAILABLE = False

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False


def _vbo_supported() -> bool:
    """Return True if VBO functions are available at import time."""
    if not OPENGL_AVAILABLE or not _NUMPY_AVAILABLE:
        return False
    try:
        from OpenGL.GL import glGenBuffers  # noqa: F811
        return callable(glGenBuffers)
    except (ImportError, AttributeError):
        return False


_VBO_SUPPORTED = _vbo_supported()


def get_opengl_install_instructions():
    """Get platform-specific instructions for installing PyOpenGL."""
    if sys.platform == 'win32':
        # Find KiCad's Python path
        python_path = sys.executable
        return f"""PyOpenGL is required but not installed in KiCad's Python environment.

To fix this, open Command Prompt as Administrator and run:

    "{python_path}" -m pip install PyOpenGL

Or if KiCad is installed in the default location:

    "C:\\Program Files\\KiCad\\10.0\\bin\\python.exe" -m pip install PyOpenGL

Then restart KiCad."""
    elif sys.platform == 'darwin':
        return f"""PyOpenGL is required but not installed in KiCad's Python environment.

To fix this, open Terminal and run:

    "{sys.executable}" -m pip install PyOpenGL

Then restart KiCad."""
    else:  # Linux
        return """PyOpenGL is required but not installed.

UBUNTU/DEBIAN (Recommended):
    sudo apt install python3-opengl

FEDORA:
    sudo dnf install python3-pyopengl

ARCH:
    sudo pacman -S python-opengl

ALTERNATIVE (if system package doesn't work):
    pip install --break-system-packages --user PyOpenGL

Then restart KiCad."""


def check_opengl_available():
    """Check if OpenGL is available and show error dialog if not."""
    if not OPENGL_AVAILABLE:
        msg = get_opengl_install_instructions()
        wx.MessageBox(msg, "Missing Dependency: PyOpenGL", wx.OK | wx.ICON_ERROR)
        return False
    return True


try:
    from .mesh_types import (Mesh)
except ImportError:
    from mesh_types import (Mesh)


class GLCanvas(glcanvas.GLCanvas):
    """OpenGL canvas for 3D rendering."""

    def __init__(self, parent):
        attribs = [
            glcanvas.WX_GL_RGBA,
            glcanvas.WX_GL_DOUBLEBUFFER,
            glcanvas.WX_GL_DEPTH_SIZE, 24,
            glcanvas.WX_GL_STENCIL_SIZE, 8,
            0
        ]
        super().__init__(parent, attribList=attribs)

        self.context = glcanvas.GLContext(self)
        self.initialized = False

        # Camera state
        self.camera_distance = 100.0
        self.camera_rot_x = 30.0  # Pitch
        self.camera_rot_z = 45.0  # Yaw
        self.camera_target = [0.0, 0.0, 0.0]

        # Mouse state
        self.last_mouse_pos = None
        self.mouse_mode = None  # 'rotate', 'pan', 'zoom'

        # Mesh layers: each has mesh, display_list, vbo, visible flag
        self._layers = {}
        self._layer_order = ['board', 'traces', 'pads', 'components', '3d_models', 'stiffeners']

        # Legacy single-mesh support (for set_mesh compatibility)
        self.mesh = None
        self.display_list = None

        # VBO support flag — set after first GL context initialisation
        self._use_vbo = False
        self._vbo_probed = False

        # Display options
        self.show_wireframe = False
        self.show_faces = True

        # Bind events
        self.Bind(wx.EVT_PAINT, self.on_paint)
        self.Bind(wx.EVT_SIZE, self.on_size)
        self.Bind(wx.EVT_MOUSE_EVENTS, self.on_mouse)
        self.Bind(wx.EVT_MOUSEWHEEL, self.on_wheel)

    def init_gl(self):
        """Initialize OpenGL settings."""
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_LIGHT1)  # Second fill light
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

        # Main light (from upper-right-front)
        glLightfv(GL_LIGHT0, GL_POSITION, [1.0, 1.0, 1.0, 0.0])
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.3, 0.3, 0.3, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.7, 0.7, 0.7, 1.0])

        # Fill light (from lower-left-back) - softer to avoid over-brightness
        glLightfv(GL_LIGHT1, GL_POSITION, [-1.0, -1.0, -0.5, 0.0])
        glLightfv(GL_LIGHT1, GL_AMBIENT, [0.0, 0.0, 0.0, 1.0])
        glLightfv(GL_LIGHT1, GL_DIFFUSE, [0.4, 0.4, 0.4, 1.0])

        # Enable two-sided lighting for 3D models with inconsistent face winding
        glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE)

        # Normalize normals (important when models have different scales)
        glEnable(GL_NORMALIZE)

        # Disable backface culling - some models have inconsistent winding
        glDisable(GL_CULL_FACE)

        # Background color (dark gray)
        glClearColor(0.2, 0.2, 0.2, 1.0)

        # Enable smooth shading
        glShadeModel(GL_SMOOTH)

        # Probe VBO support (must happen with a current GL context)
        if not self._vbo_probed:
            self._vbo_probed = True
            if _VBO_SUPPORTED:
                try:
                    test_buf = glGenBuffers(1)
                    glDeleteBuffers(1, [test_buf])
                    self._use_vbo = True
                except Exception:
                    self._use_vbo = False

        self.initialized = True

    def set_mesh(self, mesh: Mesh):
        """Set a single mesh to display (legacy interface)."""
        self.mesh = mesh

        # Delete old layer resources
        for layer in self._layers.values():
            self._delete_vbo(layer.get('vbo'))
            if layer.get('display_list') is not None:
                glDeleteLists(layer['display_list'], 1)
        self._layers = {}

        # Delete old display list
        if self.display_list is not None:
            glDeleteLists(self.display_list, 1)
            self.display_list = None

        # Auto-center camera on mesh
        if mesh and mesh.vertices:
            self._auto_center_camera(mesh.vertices)

        self.Refresh()

    def set_single_layer(self, name: str, mesh: Mesh, visible: bool = True):
        """Set or replace a single layer's mesh (called from background thread delivery)."""
        # Delete old rendering resources for this layer
        old = self._layers.get(name)
        if old:
            self._delete_vbo(old.get('vbo'))
            if old.get('display_list') is not None:
                glDeleteLists(old['display_list'], 1)

        self._layers[name] = {
            'mesh': mesh,
            'display_list': None,
            'vbo': None,
            'visible': visible,
        }

        # Auto-center camera on board layer
        if name == 'board' and mesh and mesh.vertices:
            self._auto_center_camera(mesh.vertices)

        self.Refresh()

    def set_layer_visible(self, name: str, visible: bool):
        """Toggle visibility of a layer without rebuilding."""
        if name in self._layers:
            self._layers[name]['visible'] = visible
            self.Refresh()

    def get_visible_mesh(self):
        """Merge all visible layer meshes into one (for export)."""
        if self.mesh is not None:
            return self.mesh
        if not self._layers:
            return None
        merged = Mesh()
        for name in self._layer_order:
            layer = self._layers.get(name)
            if layer and layer['visible'] and layer['mesh'] and layer['mesh'].vertices:
                merged.merge(layer['mesh'])
        return merged if merged.vertices else None

    def _auto_center_camera(self, vertices):
        """Center camera on a set of vertices."""
        xs = [v[0] for v in vertices]
        ys = [v[1] for v in vertices]
        zs = [v[2] for v in vertices]

        self.camera_target = [
            (min(xs) + max(xs)) / 2,
            (min(ys) + max(ys)) / 2,
            (min(zs) + max(zs)) / 2
        ]

        size = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
        self.camera_distance = size * 2

    def _compile_mesh_display_list(self, mesh: Mesh) -> int:
        """Compile a mesh into an OpenGL display list. Returns list ID."""
        dl = glGenLists(1)
        glNewList(dl, GL_COMPILE)

        # Draw faces
        if self.show_faces:
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

            for i, face in enumerate(mesh.faces):
                if i < len(mesh.colors):
                    r, g, b = mesh.colors[i]
                    glColor3f(r / 255.0, g / 255.0, b / 255.0)
                else:
                    glColor3f(0.2, 0.6, 0.2)

                if i < len(mesh.normals):
                    glNormal3fv(mesh.normals[i])

                if len(face) == 3:
                    glBegin(GL_TRIANGLES)
                elif len(face) == 4:
                    glBegin(GL_QUADS)
                else:
                    glBegin(GL_POLYGON)

                for vi in face:
                    if vi < len(mesh.vertices):
                        glVertex3fv(mesh.vertices[vi])

                glEnd()

        # Draw wireframe overlay
        if self.show_wireframe:
            glDisable(GL_LIGHTING)
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            glColor3f(0.0, 0.0, 0.0)
            glLineWidth(1.0)

            for face in mesh.faces:
                if len(face) == 3:
                    glBegin(GL_TRIANGLES)
                elif len(face) == 4:
                    glBegin(GL_QUADS)
                else:
                    glBegin(GL_POLYGON)

                for vi in face:
                    if vi < len(mesh.vertices):
                        glVertex3fv(mesh.vertices[vi])

                glEnd()

            glEnable(GL_LIGHTING)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

        glEndList()
        return dl

    # -----------------------------------------------------------------
    # VBO compilation / rendering
    # -----------------------------------------------------------------

    def _compile_mesh_vbo(self, mesh: Mesh) -> dict:
        """Compile mesh into VBO arrays for batched rendering.

        Flattens all faces into triangles, expands per-face normals/colours
        to per-vertex, and uploads to GPU buffers with GL_DYNAMIC_DRAW so
        that vertex positions can later be updated cheaply via
        ``_update_vbo_positions``.

        Stores a ``vertex_index_map`` (numpy int32 array) that maps each
        flat-array vertex to its index in ``mesh.vertices``.  This lets
        ``_update_vbo_positions`` do a fast vectorised gather instead of
        re-iterating over faces.

        Returns a dict with keys ``vbo_pos``, ``vbo_norm``, ``vbo_col``,
        ``count``, ``vertex_index_map``, and ``wireframe_vbo_pos``.
        """
        # --- Build flat arrays ------------------------------------------------
        positions = []
        normals = []
        colors = []
        vi_map = []  # Parallel to positions: which mesh vertex each entry came from

        verts = mesh.vertices
        n_verts = len(verts)

        for i, face in enumerate(mesh.faces):
            # Per-face normal
            if i < len(mesh.normals):
                nx, ny, nz = mesh.normals[i]
            else:
                nx, ny, nz = 0.0, 0.0, 1.0

            # Per-face colour (0-255 -> 0.0-1.0)
            if i < len(mesh.colors):
                cr, cg, cb = mesh.colors[i]
                cr, cg, cb = cr / 255.0, cg / 255.0, cb / 255.0
            else:
                cr, cg, cb = 0.2, 0.6, 0.2

            # Fan-triangulate (handles tris, quads, and arbitrary polygons)
            for j in range(1, len(face) - 1):
                i0, i1, i2 = face[0], face[j], face[j + 1]
                for vi in (i0, i1, i2):
                    if vi < n_verts:
                        vx, vy, vz = verts[vi]
                    else:
                        vx, vy, vz = 0.0, 0.0, 0.0
                        vi = 0  # Clamp for index map
                    positions.extend((vx, vy, vz))
                    normals.extend((nx, ny, nz))
                    colors.extend((cr, cg, cb))
                    vi_map.append(vi)

        count = len(positions) // 3
        if count == 0:
            return {'vbo_pos': None, 'vbo_norm': None, 'vbo_col': None,
                    'count': 0, 'vertex_index_map': None, 'wireframe_vbo_pos': None}

        pos_arr = np.array(positions, dtype=np.float32)
        norm_arr = np.array(normals, dtype=np.float32)
        col_arr = np.array(colors, dtype=np.float32)

        # --- Upload to GPU ----------------------------------------------------
        vbo_pos, vbo_norm, vbo_col = glGenBuffers(3)

        glBindBuffer(GL_ARRAY_BUFFER, vbo_pos)
        glBufferData(GL_ARRAY_BUFFER, pos_arr.nbytes, pos_arr, GL_DYNAMIC_DRAW)

        glBindBuffer(GL_ARRAY_BUFFER, vbo_norm)
        glBufferData(GL_ARRAY_BUFFER, norm_arr.nbytes, norm_arr, GL_STATIC_DRAW)

        glBindBuffer(GL_ARRAY_BUFFER, vbo_col)
        glBufferData(GL_ARRAY_BUFFER, col_arr.nbytes, col_arr, GL_STATIC_DRAW)

        glBindBuffer(GL_ARRAY_BUFFER, 0)

        return {
            'vbo_pos': vbo_pos,
            'vbo_norm': vbo_norm,
            'vbo_col': vbo_col,
            'count': count,
            'vertex_index_map': np.array(vi_map, dtype=np.int32),
            'wireframe_vbo_pos': None,
        }

    def _render_layer_vbo(self, vbo_data: dict):
        """Render a layer using VBO arrays.

        Draws filled triangles and, when ``show_wireframe`` is active,
        overlays edges in black using ``GL_LINE`` polygon mode.
        """
        if vbo_data is None or vbo_data.get('count', 0) == 0:
            return

        count = vbo_data['count']

        # --- Filled pass ---
        if self.show_faces:
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

            glEnableClientState(GL_VERTEX_ARRAY)
            glEnableClientState(GL_NORMAL_ARRAY)
            glEnableClientState(GL_COLOR_ARRAY)

            glBindBuffer(GL_ARRAY_BUFFER, vbo_data['vbo_pos'])
            glVertexPointer(3, GL_FLOAT, 0, None)

            glBindBuffer(GL_ARRAY_BUFFER, vbo_data['vbo_norm'])
            glNormalPointer(GL_FLOAT, 0, None)

            glBindBuffer(GL_ARRAY_BUFFER, vbo_data['vbo_col'])
            glColorPointer(3, GL_FLOAT, 0, None)

            glDrawArrays(GL_TRIANGLES, 0, count)

            glDisableClientState(GL_COLOR_ARRAY)
            glDisableClientState(GL_NORMAL_ARRAY)
            glDisableClientState(GL_VERTEX_ARRAY)
            glBindBuffer(GL_ARRAY_BUFFER, 0)

        # --- Wireframe overlay ---
        if self.show_wireframe:
            glDisable(GL_LIGHTING)
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            glColor3f(0.0, 0.0, 0.0)
            glLineWidth(1.0)

            glEnableClientState(GL_VERTEX_ARRAY)
            glBindBuffer(GL_ARRAY_BUFFER, vbo_data['vbo_pos'])
            glVertexPointer(3, GL_FLOAT, 0, None)

            glDrawArrays(GL_TRIANGLES, 0, count)

            glDisableClientState(GL_VERTEX_ARRAY)
            glBindBuffer(GL_ARRAY_BUFFER, 0)

            glEnable(GL_LIGHTING)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

    def _update_vbo_positions(self, vbo_data: dict, mesh: Mesh):
        """Update only vertex positions in an existing VBO (for slider changes).

        Uses the pre-built ``vertex_index_map`` from ``_compile_mesh_vbo`` for
        a fast vectorised gather: converts mesh.vertices to a numpy array,
        then indexes with the map to produce the flat position buffer.
        This is 10-50x faster than re-iterating over faces in Python.
        """
        if vbo_data is None or vbo_data.get('count', 0) == 0:
            return

        vi_map = vbo_data.get('vertex_index_map')
        if vi_map is not None and len(mesh.vertices) > 0:
            # Fast path: vectorised gather via numpy
            verts_arr = np.array(mesh.vertices, dtype=np.float32)  # (N, 3)
            # Clamp indices to valid range
            safe_map = np.clip(vi_map, 0, len(verts_arr) - 1)
            pos_arr = verts_arr[safe_map].ravel()  # Gather + flatten
        else:
            # Fallback: iterate faces (for meshes compiled without index map)
            verts = mesh.vertices
            n_verts = len(verts)
            positions = []
            for face in mesh.faces:
                for j in range(1, len(face) - 1):
                    for vi in (face[0], face[j], face[j + 1]):
                        if vi < n_verts:
                            positions.extend(verts[vi])
                        else:
                            positions.extend((0.0, 0.0, 0.0))
            pos_arr = np.array(positions, dtype=np.float32)

        glBindBuffer(GL_ARRAY_BUFFER, vbo_data['vbo_pos'])
        glBufferSubData(GL_ARRAY_BUFFER, 0, pos_arr.nbytes, pos_arr)
        glBindBuffer(GL_ARRAY_BUFFER, 0)

    def _delete_vbo(self, vbo_data: dict):
        """Delete VBO buffers from the GPU."""
        if vbo_data is None:
            return
        ids = []
        for key in ('vbo_pos', 'vbo_norm', 'vbo_col', 'wireframe_vbo_pos'):
            buf_id = vbo_data.get(key)
            if buf_id is not None:
                ids.append(buf_id)
        if ids:
            try:
                glDeleteBuffers(len(ids), ids)
            except Exception:
                pass  # Context may already be destroyed

    # -----------------------------------------------------------------
    # Display-list helpers (fallback path)
    # -----------------------------------------------------------------

    def build_display_list(self):
        """Build OpenGL display list for the legacy single mesh."""
        if self.mesh is None:
            return
        if self._use_vbo:
            # In VBO mode the legacy path is not used, but keep for compat.
            self.display_list = self._compile_mesh_display_list(self.mesh)
        else:
            self.display_list = self._compile_mesh_display_list(self.mesh)

    def _ensure_layer_rendering(self):
        """Build VBOs or display lists for any visible layers that need them."""
        for name, layer in self._layers.items():
            mesh = layer.get('mesh')
            if not (layer['visible'] and mesh and mesh.vertices):
                continue

            if self._use_vbo:
                if layer.get('vbo') is None:
                    layer['vbo'] = self._compile_mesh_vbo(mesh)
            else:
                if layer.get('display_list') is None:
                    layer['display_list'] = self._compile_mesh_display_list(mesh)

    # Keep old name as alias for any external callers
    _ensure_layer_display_lists = _ensure_layer_rendering

    def on_paint(self, event):
        """Handle paint event."""
        dc = wx.PaintDC(self)
        self.SetCurrent(self.context)

        if not self.initialized:
            self.init_gl()

        # Build rendering resources (VBO or display list) if needed
        if self.mesh is not None and self.display_list is None:
            self.build_display_list()
        if self._layers:
            self._ensure_layer_rendering()

        # Clear buffers
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Set up projection
        width, height = self.GetClientSize()
        if height == 0:
            height = 1

        glViewport(0, 0, width, height)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45.0, width / height, 0.1, 10000.0)

        # Set up modelview (camera)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()

        # Camera transformation
        glTranslatef(0, 0, -self.camera_distance)
        glRotatef(self.camera_rot_x, 1, 0, 0)
        glRotatef(self.camera_rot_z, 0, 0, 1)
        # Flip Y axis: KiCad Y points down, OpenGL Y points up
        glScalef(1.0, -1.0, 1.0)
        glTranslatef(-self.camera_target[0], -self.camera_target[1], -self.camera_target[2])

        # Draw layers (multi-layer mode)
        if self._layers:
            if self._use_vbo:
                for name in self._layer_order:
                    layer = self._layers.get(name)
                    if layer and layer['visible'] and layer.get('vbo') is not None:
                        self._render_layer_vbo(layer['vbo'])
            else:
                for name in self._layer_order:
                    layer = self._layers.get(name)
                    if layer and layer['visible'] and layer.get('display_list') is not None:
                        glCallList(layer['display_list'])
        # Legacy single mesh fallback
        elif self.display_list is not None:
            glCallList(self.display_list)

        # Draw axes for reference
        self.draw_axes()

        self.SwapBuffers()

    def draw_axes(self):
        """Draw coordinate axes."""
        glDisable(GL_LIGHTING)
        glLineWidth(2.0)

        axis_length = self.camera_distance * 0.1

        glBegin(GL_LINES)
        # X axis - red
        glColor3f(1, 0, 0)
        glVertex3f(0, 0, 0)
        glVertex3f(axis_length, 0, 0)

        # Y axis - green
        glColor3f(0, 1, 0)
        glVertex3f(0, 0, 0)
        glVertex3f(0, axis_length, 0)

        # Z axis - blue
        glColor3f(0, 0, 1)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 0, axis_length)
        glEnd()

        glEnable(GL_LIGHTING)

    def on_size(self, event):
        """Handle resize event."""
        self.Refresh()

    def on_mouse(self, event):
        """Handle mouse events."""
        if event.LeftDown():
            self.last_mouse_pos = event.GetPosition()
            self.mouse_mode = 'rotate'
            self.CaptureMouse()

        elif event.MiddleDown():
            self.last_mouse_pos = event.GetPosition()
            self.mouse_mode = 'pan'
            self.CaptureMouse()

        elif event.RightDown():
            self.last_mouse_pos = event.GetPosition()
            self.mouse_mode = 'zoom'
            self.CaptureMouse()

        elif event.LeftUp() or event.MiddleUp() or event.RightUp():
            self.mouse_mode = None
            if self.HasCapture():
                self.ReleaseMouse()

        elif event.Dragging() and self.last_mouse_pos is not None:
            pos = event.GetPosition()
            dx = pos.x - self.last_mouse_pos.x
            dy = pos.y - self.last_mouse_pos.y

            if self.mouse_mode == 'rotate':
                self.camera_rot_z += dx * 0.5
                self.camera_rot_x += dy * 0.5
                # Allow full rotation (no clamping) to view from below

            elif self.mouse_mode == 'pan':
                scale = self.camera_distance * 0.002
                # Pan in screen space
                rad_z = math.radians(self.camera_rot_z)
                self.camera_target[0] -= (dx * math.cos(rad_z) + dy * math.sin(rad_z)) * scale
                self.camera_target[1] -= (-dx * math.sin(rad_z) + dy * math.cos(rad_z)) * scale

            elif self.mouse_mode == 'zoom':
                self.camera_distance *= 1.0 + dy * 0.01
                self.camera_distance = max(1.0, min(10000.0, self.camera_distance))

            self.last_mouse_pos = pos
            self.Refresh()

    def on_wheel(self, event):
        """Handle mouse wheel for zoom."""
        rotation = event.GetWheelRotation()
        if rotation > 0:
            self.camera_distance *= 0.9
        else:
            self.camera_distance *= 1.1

        self.camera_distance = max(1.0, min(10000.0, self.camera_distance))
        self.Refresh()

    def set_wireframe(self, show: bool):
        """Toggle wireframe display."""
        self.show_wireframe = show

        if self._use_vbo:
            # VBO path: wireframe is handled at render time, no rebuild needed.
            # But display-list layers (if any) need invalidation.
            pass
        else:
            # Display list path: wireframe is baked in, must rebuild.
            if self.display_list is not None:
                glDeleteLists(self.display_list, 1)
                self.display_list = None
            # Invalidate layer display lists too
            for layer in self._layers.values():
                if layer.get('display_list') is not None:
                    glDeleteLists(layer['display_list'], 1)
                    layer['display_list'] = None

        self.Refresh()
