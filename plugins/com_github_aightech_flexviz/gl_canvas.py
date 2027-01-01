"""OpenGL canvas that draws the board layers, and the check that PyOpenGL is installed."""

import math
import os
import sys

import wx
import wx.glcanvas as glcanvas

# Both packages are checked here, so that the plugin can say what is missing
try:
    from OpenGL.GL import *
    from OpenGL.GLU import gluPerspective
    OPENGL_AVAILABLE = True
except ImportError:
    OPENGL_AVAILABLE = False
try:
    import numpy  # noqa: F401
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False


def missing_packages() -> list:
    """Names of the Python packages that the viewer needs and cannot find."""
    found = {"PyOpenGL": OPENGL_AVAILABLE, "numpy": NUMPY_AVAILABLE}
    return [name for name, is_there in found.items() if not is_there]


def _python_program() -> str:
    """Path of the Python in use. Inside KiCad, sys.executable can be KiCad itself."""
    folders = [os.path.dirname(sys.executable), os.path.join(sys.prefix, "bin"), sys.prefix]
    for folder in folders:
        for name in ("python.exe", "python3"):
            if os.path.exists(os.path.join(folder, name)):
                return os.path.join(folder, name)
    return sys.executable


def install_instructions(packages: list) -> str:
    """How to install missing packages on this system."""
    names = " ".join(packages)
    if sys.platform == "linux":
        system = {"PyOpenGL": ("python3-opengl", "python3-pyopengl", "python-opengl"),
                  "numpy": ("python3-numpy", "python3-numpy", "python-numpy")}
        debian, fedora, arch = (" ".join(system[p][i] for p in packages) for i in range(3))
        how = f"""Debian, Ubuntu:  sudo apt install {debian}
Fedora:  sudo dnf install {fedora}
Arch:  sudo pacman -S {arch}"""
    else:
        how = f'"{_python_program()}" -m pip install {names}'
    return f"""The viewer needs {" and ".join(packages)}, which KiCad's Python does not have.

Run this in a terminal, then restart KiCad:

{how}"""


def check_packages() -> bool:
    """Check that the viewer can run, and tell the user what to install if not."""
    missing = missing_packages()
    if missing:
        wx.MessageBox(install_instructions(missing), "Missing packages", wx.OK | wx.ICON_ERROR)
    return not missing


if not missing_packages():
    try:
        from .flat_mesh import merged_mesh
        from .gl_layers import FoldedLayer, PlacedModels
        from .model_layer import ModelLayer
    except ImportError:
        from flat_mesh import merged_mesh
        from gl_layers import FoldedLayer, PlacedModels
        from model_layer import ModelLayer

BACKGROUND_TOP = (0.36, 0.40, 0.46)
BACKGROUND_BOTTOM = (0.13, 0.15, 0.18)
LAYER_ORDER = ["board", "traces", "pads", "components", "3d_models", "stiffeners"]


class GLCanvas(glcanvas.GLCanvas):
    """OpenGL canvas for 3D rendering."""

    def __init__(self, parent):
        attribs = [
            glcanvas.WX_GL_RGBA,
            glcanvas.WX_GL_DOUBLEBUFFER,
            glcanvas.WX_GL_DEPTH_SIZE, 24,
            glcanvas.WX_GL_STENCIL_SIZE, 8,
        ]
        smooth = [glcanvas.WX_GL_SAMPLE_BUFFERS, 1, glcanvas.WX_GL_SAMPLES, 4]
        if glcanvas.GLCanvas.IsDisplaySupported(attribs + smooth + [0]):
            attribs += smooth
        super().__init__(parent, attribList=attribs + [0])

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

        # Layers by name. "mesh" is a FlatMesh or a ModelLayer, "drawn" its data on
        # the graphics card, and "folded" says if that follows the current angles
        self._layers = {}
        self._old = []  # data of replaced layers, deleted at the next paint
        self._use_buffers = False

        # Display options
        self.show_wireframe = False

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

        # Light both sides: some models have triangles that face inwards. The view
        # mirrors Y, so triangles that face outwards turn clockwise on screen.
        glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE)
        glFrontFace(GL_CW)

        # Normalize normals (important when models have different scales)
        glEnable(GL_NORMALIZE)

        # Disable backface culling - some models have inconsistent winding
        glDisable(GL_CULL_FACE)

        # Enable smooth shading
        glShadeModel(GL_SMOOTH)

        # Buffers need OpenGL 1.5
        try:
            glDeleteBuffers(1, [glGenBuffers(1)])
            self._use_buffers = True
        except Exception:
            self._use_buffers = False

        self.initialized = True

    # -- layers ------------------------------------------------------------------

    def set_layer(self, name: str, mesh, folding, visible: bool = True):
        """Show a layer, or replace it. `folding` must know the groups of the layer."""
        old = self._layers.get(name)
        if old and old["drawn"]:
            self._old.append(old["drawn"])
        self._layers[name] = {"mesh": mesh, "folding": folding, "drawn": None, "folded": False, "visible": visible}
        self.Refresh()

    def has_layer(self, name: str) -> bool:
        return name in self._layers

    def set_layer_visible(self, name: str, visible: bool):
        """Show or hide a layer without building it again."""
        if name in self._layers:
            self._layers[name]["visible"] = visible
            self.Refresh()

    def fold(self):
        """Redraw with the angles that the folding has now."""
        for layer in self._layers.values():
            layer["folded"] = False
        self.Refresh()

    def _prepare_layers(self):
        """Bring the graphics card up to date. Needs the OpenGL context."""
        while self._old:
            self._old.pop().delete()
        for layer in self._layers.values():
            if not layer["visible"]:
                continue
            if layer["drawn"] is None:
                kind = PlacedModels if isinstance(layer["mesh"], ModelLayer) else FoldedLayer
                layer["drawn"] = kind(layer["mesh"], layer["folding"], self._use_buffers)
            elif not layer["folded"]:
                layer["drawn"].fold(layer["folding"])
            layer["folded"] = True

    def get_visible_mesh(self):
        """Merge all visible layers into one folded mesh, for export."""
        mesh = merged_mesh([(layer["mesh"], layer["folding"]) for layer in self._visible_layers()])
        return mesh if mesh.vertices else None

    def _visible_layers(self) -> list:
        return [self._layers[n] for n in LAYER_ORDER if n in self._layers and self._layers[n]["visible"]]

    def center_camera(self):
        """Look at the middle of the board from a distance that shows all of it."""
        board = self._layers.get("board")
        if not board or not board["mesh"].triangle_count:
            return
        points, _ = board["mesh"].world(board["folding"])
        low, high = points.min(axis=0), points.max(axis=0)
        self.camera_target = ((low + high) / 2).tolist()
        self.camera_distance = float((high - low).max()) * 2
        self.Refresh()

    def on_paint(self, event):
        """Handle paint event."""
        wx.PaintDC(self)  # tells the system that the window is being painted
        self.draw()
        self.SwapBuffers()

    def draw(self):
        """Draw the scene into the back buffer."""
        self.SetCurrent(self.context)

        if not self.initialized:
            self.init_gl()

        self._prepare_layers()
        # Set up projection
        width, height = self.GetClientSize()
        if height == 0:
            height = 1

        glViewport(0, 0, width, height)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self._draw_background()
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

        drawn = [layer["drawn"] for layer in self._visible_layers()]
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        for layer in drawn:
            layer.draw()
        if self.show_wireframe:
            glDisable(GL_LIGHTING)
            glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            glColor3f(0.0, 0.0, 0.0)
            glLineWidth(1.0)
            for layer in drawn:
                layer.draw(shaded=False)
            glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
            glEnable(GL_LIGHTING)

        self._draw_axes()

    def _draw_background(self):
        """Fill the view with a soft gradient."""
        for matrix in (GL_PROJECTION, GL_MODELVIEW):
            glMatrixMode(matrix)
            glLoadIdentity()
        glDisable(GL_LIGHTING)
        glDisable(GL_DEPTH_TEST)
        glBegin(GL_TRIANGLE_STRIP)
        for y, color in ((-1, BACKGROUND_BOTTOM), (1, BACKGROUND_TOP)):
            glColor3f(*color)
            glVertex2f(-1, y)
            glVertex2f(1, y)
        glEnd()
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)

    def _draw_axes(self):
        """Show the directions of KiCad's axes in the corner: X red, Y green, Z blue."""
        size = self.FromDIP(90)
        glViewport(0, 0, size, size)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(-1.4, 1.4, -1.4, 1.4, -2, 2)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glRotatef(self.camera_rot_x, 1, 0, 0)
        glRotatef(self.camera_rot_z, 0, 0, 1)
        glScalef(1.0, -1.0, 1.0)

        glDisable(GL_LIGHTING)
        glDisable(GL_DEPTH_TEST)
        glLineWidth(2.5)
        glBegin(GL_LINES)
        for axis, color in enumerate(((0.95, 0.35, 0.35), (0.4, 0.85, 0.4), (0.4, 0.6, 1.0))):
            glColor3f(*color)
            glVertex3f(0, 0, 0)
            glVertex3f(*(1.0 if i == axis else 0.0 for i in range(3)))
        glEnd()
        glEnable(GL_DEPTH_TEST)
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
        self.Refresh()
