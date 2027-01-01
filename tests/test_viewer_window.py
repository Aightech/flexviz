"""Drive the real viewer window.

Needs wxPython, PyOpenGL and a display. Opt in with FLEXVIZ_GUI_TESTS=1, for
example under xvfb-run, so a normal test run never opens windows.
"""

import os
import time

import pytest

if not os.environ.get("FLEXVIZ_GUI_TESTS"):
    pytest.skip("set FLEXVIZ_GUI_TESTS=1 to run window tests", allow_module_level=True)

import numpy as np
import wx
from OpenGL import GL

import viewer
from config import FlexConfig
from geometry import extract_geometry
from kicad_parser import KiCadPCB
from markers import detect_fold_markers
from model_files import add_model


@pytest.fixture(scope="module")
def app():
    app = wx.App()
    app.SetExitOnFrameDelete(False)
    yield app


@pytest.fixture
def open_viewer(app):
    frames = []

    def _open(text, config=None, **kwargs):
        pcb = KiCadPCB.parse(text)
        frame = viewer.FlexViewerFrame(None, extract_geometry(pcb), detect_fold_markers(pcb),
                                       config=config, pcb=pcb, **kwargs)
        frame.Show()
        frames.append(frame)
        settle(app, frame)
        return frame

    yield _open
    for frame in frames:
        frame.Destroy()


def settle(app, frame, timeout=20):
    """Run the event loop until the viewer reports it is ready."""
    deadline = time.time() + timeout
    ready_since = None
    timer = wx.Timer()

    def check(_event):
        nonlocal ready_since
        ready = frame.GetStatusBar().GetStatusText() == "Ready"
        ready_since = (ready_since or time.time()) if ready else None
        if time.time() > deadline or (ready_since and time.time() - ready_since > 0.3):
            app.ExitMainLoop()

    timer.Bind(wx.EVT_TIMER, check)
    timer.Start(20)
    app.MainLoop()
    timer.Stop()
    assert ready_since, f"viewer never settled: {frame.GetStatusBar().GetStatusText()!r}"


def click(checkbox, value):
    checkbox.SetValue(value)
    event = wx.CommandEvent(wx.wxEVT_CHECKBOX, checkbox.GetId())
    event.SetInt(int(value))
    checkbox.ProcessEvent(event)


def vertices(frame, layer):
    """Folded corners of a layer."""
    entry = frame.canvas._layers.get(layer)
    return entry["mesh"].world(entry["folding"])[0].tolist() if entry else []


def picture(frame):
    """What the 3D view draws, as rows of pixels."""
    canvas = frame.canvas
    canvas.draw()
    width, height = canvas.GetClientSize()
    GL.glReadBuffer(GL.GL_BACK)
    GL.glFinish()
    data = GL.glReadPixels(0, 0, width, height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
    return np.frombuffer(data, np.uint8).reshape(height, width, 3).astype(int)


class FakeKiCad:
    """Stands in for a running KiCad: hands out whatever board text it is given."""

    def __init__(self, text):
        self.text = text

    def get_board(self):
        return self

    def get_as_string(self):
        return self.text


@pytest.fixture
def fold_board(fold_pcb_path):
    return fold_pcb_path.read_text()


@pytest.fixture
def stiffener_board(fold_board):
    box = extract_geometry(KiCadPCB.parse(fold_board)).outline.bounding_box
    x, y = box.min_x + 1, box.min_y + 1
    shape = f'(gr_rect (start {x} {y}) (end {x + 3} {y + 3}) (layer "User.2"))'
    return fold_board.rstrip()[:-1] + shape + ")"


def test_board_is_drawn(open_viewer, fold_board):
    assert len(vertices(open_viewer(fold_board), "board")) > 100


def test_refresh_picks_up_an_angle_edited_in_kicad(app, open_viewer, fold_board):
    kicad = FakeKiCad(fold_board)
    frame = open_viewer(fold_board, kicad_ipc=kicad)
    kicad.text = fold_board.replace("90", "33", 1) if '"90' not in fold_board else fold_board.replace('"90', '"33')
    edited = [m.angle_degrees for m in detect_fold_markers(KiCadPCB.parse(kicad.text))]
    assert 33 in edited

    frame.on_refresh(None)
    settle(app, frame)

    assert [s.get_angle() for s in frame.fold_sliders] == edited


def test_refresh_keeps_an_angle_tried_in_the_viewer(app, open_viewer, fold_board):
    frame = open_viewer(fold_board, kicad_ipc=FakeKiCad(fold_board))
    frame.fold_sliders[0].set_angle(12)
    frame.on_fold_angle_changed(0, 12)
    settle(app, frame)

    frame.on_refresh(None)
    settle(app, frame)

    assert frame.fold_sliders[0].get_angle() == 12


def test_stiffeners_come_back_after_a_rebuild_while_hidden(app, open_viewer, stiffener_board):
    frame = open_viewer(stiffener_board, config=FlexConfig(stiffener_thickness=0.2))
    shown = vertices(frame, "stiffeners")
    assert shown

    click(frame.cb_stiffeners, False)
    frame.update_mesh()
    settle(app, frame)
    click(frame.cb_stiffeners, True)
    settle(app, frame)

    assert vertices(frame, "stiffeners") == shown


def test_layer_hidden_during_an_angle_change_is_correct_when_shown(app, open_viewer, test_data_dir):
    text = (test_data_dir / "h_shape.kicad_pcb").read_text()
    frame = open_viewer(text)
    click(frame.cb_pads, True)
    settle(app, frame)
    click(frame.cb_pads, False)
    for i, slider in enumerate(frame.fold_sliders):
        slider.set_angle(20)
        frame.on_fold_angle_changed(i, 20)
    settle(app, frame)
    click(frame.cb_pads, True)
    settle(app, frame)
    after_toggle = vertices(frame, "pads")

    frame.update_mesh()
    settle(app, frame)

    assert after_toggle == vertices(frame, "pads")


def visible_controls(panel):
    return [c for c in panel.GetChildren() if c.IsShown() and not isinstance(c, wx.StaticBox)]


def test_no_control_is_clipped_or_covered(open_viewer, test_data_dir):
    frame = open_viewer((test_data_dir / "h_shape.kicad_pcb").read_text())
    controls = visible_controls(frame.fold_panel)

    clipped = [c.GetLabel() or type(c).__name__ for c in controls
               if c.GetSize().width < c.GetBestSize().width and not isinstance(c, wx.TextCtrl)]
    covered = [(a.GetLabel(), b.GetLabel()) for i, a in enumerate(controls) for b in controls[i + 1:]
               if a.GetRect().Intersects(b.GetRect())]

    assert clipped == []
    assert covered == []


@pytest.fixture
def h_shape_viewer(app, open_viewer, test_data_dir):
    frame = open_viewer((test_data_dir / "h_shape.kicad_pcb").read_text())
    for box in (frame.cb_traces, frame.cb_pads):
        click(box, True)
    return frame


def test_the_board_follows_the_angle_control_at_once(h_shape_viewer):
    """No thread and no new layers: the next picture already shows the new angle."""
    frame = h_shape_viewer
    before, shape_before = picture(frame), vertices(frame, "board")
    drawn = {name: layer["drawn"] for name, layer in frame.canvas._layers.items()}

    frame.on_fold_angle_changed(0, 10)

    assert vertices(frame, "board") != shape_before
    assert (picture(frame) != before).any()
    assert {name: layer["drawn"] for name, layer in frame.canvas._layers.items()} == drawn


def test_going_back_to_an_angle_gives_the_same_picture(h_shape_viewer):
    frame = h_shape_viewer
    angle = frame.fold_markers[0].angle_degrees
    before = picture(frame)
    frame.on_fold_angle_changed(0, 10)
    picture(frame)
    frame.on_fold_angle_changed(0, angle)
    assert (picture(frame) == before).all()


def test_the_camera_stays_where_the_user_put_it(app, h_shape_viewer):
    frame = h_shape_viewer
    frame.canvas.camera_target, frame.canvas.camera_distance = [1, 2, 3], 55
    frame.on_fold_angle_changed(0, 10)
    frame.update_mesh()
    settle(app, frame)
    assert (frame.canvas.camera_target, frame.canvas.camera_distance) == ([1, 2, 3], 55)
    frame.on_reset_view(None)
    assert frame.canvas.camera_target != [1, 2, 3]


def test_same_picture_without_graphics_card_buffers(app, h_shape_viewer):
    frame = h_shape_viewer
    with_buffers = picture(frame)
    frame.canvas._use_buffers = False
    frame.update_mesh()
    settle(app, frame)
    frame.canvas._prepare_layers()
    assert frame.canvas._layers["board"]["drawn"].data.buffer is None
    # Some drivers round differently on the two paths, which shows at the edges
    different = (abs(picture(frame) - with_buffers).max(axis=2) > 8).mean()
    assert different < 0.002, f"{different:.2%} of the pixels differ"


def test_wireframe_changes_the_picture(h_shape_viewer):
    before = picture(h_shape_viewer)
    click(h_shape_viewer.cb_wireframe, True)
    assert (picture(h_shape_viewer) != before).any()


def test_design_is_checked_after_the_last_angle_change(app, h_shape_viewer):
    frame = h_shape_viewer
    checks = []
    frame.run_validation = lambda stiffeners: checks.append(frame.fold_markers[0].angle_degrees)
    for angle in range(10, 60, 5):
        frame.on_fold_angle_changed(0, angle)
    wx.CallLater(3 * viewer.CHECK_DELAY, app.ExitMainLoop)
    app.MainLoop()
    assert checks == [55]


def test_models_are_loaded_when_they_are_first_shown(app, open_viewer, tmp_path, monkeypatch):
    monkeypatch.setenv("KICAD_CACHE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("FLEXVIZ_CACHE_DIR", str(tmp_path / "flexviz"))
    cache = tmp_path / "home" / "kicad" / "10.0"
    (cache / "3d").mkdir(parents=True)
    model = add_model(tmp_path, cache)
    frame = open_viewer(f"""(kicad_pcb (general (thickness 1)) (layers (0 "F.Cu" signal))
      (gr_rect (start 0 0) (end 20 10) (layer "Edge.Cuts"))
      (footprint "a:b" (layer "F.Cu") (at 5 5) (model "{model}" (offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0)))))""")
    assert vertices(frame, "3d_models") == []
    click(frame.cb_3d_models, True)
    settle(app, frame)
    assert np.min(vertices(frame, "3d_models"), axis=0) == pytest.approx((5, 4, 0))


@pytest.mark.parametrize("program, python", [("kicad.exe", "python.exe"), ("python.exe", "python.exe")])
def test_install_command_names_python_and_not_kicad(tmp_path, monkeypatch, program, python):
    """Inside KiCad, sys.executable can be KiCad's own program."""
    import gl_canvas
    for name in ("kicad.exe", "python.exe"):
        (tmp_path / name).touch()
    monkeypatch.setattr(gl_canvas.sys, "platform", "win32")
    monkeypatch.setattr(gl_canvas.sys, "executable", str(tmp_path / program))
    text = gl_canvas.install_instructions(["PyOpenGL", "numpy"])
    assert f'"{tmp_path / python}" -m pip install PyOpenGL numpy' in text
