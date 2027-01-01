"""Drive the real viewer window.

Needs wxPython, PyOpenGL and a display. Opt in with FLEXVIZ_GUI_TESTS=1, for
example under xvfb-run, so a normal test run never opens windows.
"""

import os
import time

import pytest

if not os.environ.get("FLEXVIZ_GUI_TESTS"):
    pytest.skip("set FLEXVIZ_GUI_TESTS=1 to run window tests", allow_module_level=True)

import wx

import viewer
from config import FlexConfig
from geometry import extract_geometry
from kicad_parser import KiCadPCB
from markers import detect_fold_markers


@pytest.fixture(scope="module")
def app():
    yield wx.App()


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
    loop = wx.GUIEventLoop()
    activator = wx.EventLoopActivator(loop)
    deadline = time.time() + timeout
    quiet_since = None
    while time.time() < deadline:
        while loop.Pending():
            loop.Dispatch()
        app.ProcessPendingEvents()
        loop.ProcessIdle()
        ready = frame.GetStatusBar().GetStatusText() == "Ready"
        quiet_since = (quiet_since or time.time()) if ready else None
        if quiet_since and time.time() - quiet_since > 0.3:
            del activator
            return
        time.sleep(0.01)
    raise AssertionError(f"viewer never settled: {frame.GetStatusBar().GetStatusText()!r}")


def click(checkbox, value):
    checkbox.SetValue(value)
    event = wx.CommandEvent(wx.wxEVT_CHECKBOX, checkbox.GetId())
    event.SetInt(int(value))
    checkbox.ProcessEvent(event)


def vertices(frame, layer):
    entry = frame.canvas._layers.get(layer)
    return list(entry["mesh"].vertices) if entry and entry["mesh"] else []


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
