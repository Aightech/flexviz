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


def assert_same_picture(one, other):
    """Drivers may round colours differently from one picture to the next, mostly at the edges."""
    different = (abs(one - other).max(axis=2) > 8).mean()
    assert different < 0.002, f"{different:.2%} of the pixels differ"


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


def panels(window):
    """All panels below a window that have controls."""
    children = [c for c in window.GetChildren() if c.IsShownOnScreen() and not c.IsTopLevel()]
    found = [p for c in children if isinstance(c, (wx.Panel, wx.SplitterWindow, wx.BookCtrlBase)) for p in panels(c)]
    return found + ([window] if isinstance(window, wx.Panel) else [])


def assert_no_control_is_clipped_or_covered(app, frame):
    wx.CallLater(200, app.ExitMainLoop)
    app.MainLoop()

    checked, clipped, covered = 0, [], []
    for panel in panels(frame):
        # On macOS the scroll bar of a panel is one of its children, beside the scrolled area
        controls = [c for c in panel.GetChildren() if c.IsShown() and not isinstance(c, wx.ScrollBar)]
        scrolls = isinstance(panel, wx.ScrolledWindow)
        for i, c in enumerate(controls):
            checked += 1
            name = c.GetLabel() or type(c).__name__
            if isinstance(c, (wx.StaticText, wx.CheckBox, wx.Button, wx.Choice, wx.SpinCtrl, wx.SpinCtrlDouble)):
                if c.GetSize().width < c.GetBestSize().width:
                    clipped.append(name)
            if c.GetRect().right > panel.GetClientSize().width or (
                    not scrolls and c.GetRect().bottom > panel.GetClientSize().height):
                clipped.append(f"{name} leaves its panel")
            covered += [(name, other.GetLabel()) for other in controls[i + 1:] if c.GetRect().Intersects(other.GetRect())]

    assert checked > 20
    assert clipped == []
    assert covered == []


@pytest.mark.parametrize("page", [0, 1])
def test_no_control_is_clipped_or_covered(app, open_viewer, test_data_dir, page):
    frame = open_viewer((test_data_dir / "h_shape.kicad_pcb").read_text())
    frame.pages.SetSelection(page)
    assert_no_control_is_clipped_or_covered(app, frame)


def test_all_settings_can_be_reached_in_a_small_window(app, open_viewer, fold_board):
    frame = open_viewer(fold_board)
    frame.pages.SetSelection(1)
    frame.SetClientSize(frame.GetClientSize().width, frame.FromDIP(450))
    wx.CallLater(200, app.ExitMainLoop)
    app.MainLoop()
    page = frame.pages.GetCurrentPage()
    lowest = max(c.GetRect().bottom for c in page.GetChildren() if not isinstance(c, wx.ScrollBar))
    assert page.GetVirtualSize().height > lowest > page.GetClientSize().height


def test_controls_are_not_clipped_after_a_refresh(app, open_viewer, test_data_dir):
    """Refreshing and saving angles both make the controls of the folds again."""
    frame = open_viewer((test_data_dir / "h_shape.kicad_pcb").read_text())
    frame.kicad_ipc = FakeKiCad((test_data_dir / "h_shape.kicad_pcb").read_text())
    frame.on_refresh(None)
    settle(app, frame)
    assert_no_control_is_clipped_or_covered(app, frame)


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
    with pytest.raises(AssertionError):
        assert_same_picture(picture(frame), before)
    frame.on_fold_angle_changed(0, angle)
    assert_same_picture(picture(frame), before)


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
    assert_same_picture(picture(frame), with_buffers)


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


# -- named angles ------------------------------------------------------------------------
# On the H shape, folds 4 and 5 are "ang", fold 2 is "2*ang2", and the others are numbers.

def angles(frame):
    """Angle of each fold, after checking that the controls and the 3D view agree."""
    shown = [row.get_angle() for row in frame.fold_sliders]
    assert shown == [m.angle_degrees for m in frame.fold_markers]
    return shown


def type_angle(row, text):
    """Type in the number field of a row and press Enter."""
    row.field.SetValue(text)
    event = wx.CommandEvent(wx.wxEVT_TEXT_ENTER, row.field.GetId())
    row.field.ProcessEvent(event)


def drag_slider(row, value):
    row.slider.SetValue(value)
    row.slider.ProcessEvent(wx.CommandEvent(wx.wxEVT_SLIDER, row.slider.GetId()))


def test_named_angle_moves_all_its_folds(h_shape_viewer):
    frame = h_shape_viewer
    before, shape = angles(frame), vertices(frame, "board")
    assert list(frame.named_rows) == ["ang", "ang2"]

    type_angle(frame.named_rows["ang"], "20")

    expected = list(before)
    expected[3] = expected[4] = 20
    assert angles(frame) == expected
    together = vertices(frame, "board")
    assert together != shape

    type_angle(frame.named_rows["ang"], "50")
    for fold in (3, 4):
        type_angle(frame.fold_sliders[fold], "20")
    assert vertices(frame, "board") == together


def test_formula_follows_its_name(h_shape_viewer):
    drag_slider(h_shape_viewer.named_rows["ang2"], -15)
    assert angles(h_shape_viewer)[1] == -30


def test_fold_changed_on_its_own_is_marked_until_its_name_changes(h_shape_viewer):
    frame = h_shape_viewer
    type_angle(frame.fold_sliders[3], "-7.5")
    assert angles(frame)[3:5] == [-7.5, 50]
    assert [row.differs for row in frame.fold_sliders[3:5]] == [True, False]

    drag_slider(frame.named_rows["ang"], 30)

    assert angles(frame)[3:5] == [30, 30]
    assert [row.differs for row in frame.fold_sliders[3:5]] == [False, False]


def test_refresh_keeps_a_named_angle_unless_the_board_changed_it(app, h_shape_viewer, test_data_dir):
    frame = h_shape_viewer
    text = (test_data_dir / "h_shape.kicad_pcb").read_text()
    frame.kicad_ipc = kicad = FakeKiCad(text)
    type_angle(frame.named_rows["ang"], "20")
    type_angle(frame.named_rows["ang2"], "10")

    frame.on_refresh(None)
    settle(app, frame)
    assert {n: r.get_angle() for n, r in frame.named_rows.items()} == {"ang": 20, "ang2": 10}
    assert [angles(frame)[i] for i in (1, 3, 4)] == [20, 20, 20]

    kicad.text = text.replace('"ang=50"', '"ang=35"')
    frame.on_refresh(None)
    settle(app, frame)
    assert {n: r.get_angle() for n, r in frame.named_rows.items()} == {"ang": 35, "ang2": 10}
    assert [angles(frame)[i] for i in (1, 3, 4)] == [20, 35, 35]
    assert not any(row.differs for row in frame.fold_sliders)


def test_fold_that_gets_a_name_in_kicad_follows_the_tried_value(app, h_shape_viewer, test_data_dir):
    frame = h_shape_viewer
    text = (test_data_dir / "h_shape.kicad_pcb").read_text()
    frame.kicad_ipc = kicad = FakeKiCad(text)
    type_angle(frame.named_rows["ang2"], "10")
    kicad.text = text.replace('"2*ang2"', '"3*ang2"')
    frame.on_refresh(None)
    settle(app, frame)
    assert angles(frame)[1] == 30


def test_no_named_section_without_names(open_viewer, fold_board):
    frame = open_viewer(fold_board)
    assert frame.named_rows == {}


@pytest.mark.parametrize("text, expected", [("12,5", 12.5), ("-400", -360), ("30°", 30), ("abc", 45), ("", 45)])
def test_typed_angle(h_shape_viewer, text, expected):
    row = h_shape_viewer.fold_sliders[0]
    assert row.get_angle() == 45
    type_angle(row, text)
    assert angles(h_shape_viewer)[0] == expected
    assert float(row.field.GetValue()) == expected


def test_scrolling_over_a_slider_does_not_fold(h_shape_viewer):
    row = h_shape_viewer.fold_sliders[0]
    event = wx.MouseEvent(wx.wxEVT_MOUSEWHEEL)
    event.SetWheelRotation(120)
    event.SetWheelDelta(120)
    event.SetEventObject(row.slider)
    assert row.slider.ProcessEvent(event)  # handled, so the slider itself does not see it
    assert angles(h_shape_viewer)[0] == 45


def test_all_design_problems_are_listed(h_shape_viewer):
    frame = h_shape_viewer
    for row in frame.fold_sliders:
        type_angle(row, "300")
    frame.run_validation([])
    assert len(frame.validation_details.GetValue().splitlines()) >= 8


def test_design_checks_follow_the_angle(h_shape_viewer):
    """A sharper fold has a smaller radius, also when it is only tried out here."""
    frame = h_shape_viewer
    frame.config.min_bend_radius_factor = 12

    def problems():
        frame.run_validation([])
        return [line for line in frame.validation_details.GetValue().splitlines() if "Fold 6: radius" in line]

    assert problems() and problems()[0].startswith("Error")
    type_angle(frame.fold_sliders[5], "10")
    assert problems() == []


def test_errors_are_listed_before_warnings(h_shape_viewer):
    set_number(h_shape_viewer.spin_min_radius, 12)
    kinds = [line.split(":")[0] for line in h_shape_viewer.validation_details.GetValue().splitlines()]
    assert set(kinds) == {"Error", "Warning"}
    assert kinds == sorted(kinds)


def test_window_fits_on_the_screen(h_shape_viewer):
    screen = wx.Display(0).GetClientArea()
    size = h_shape_viewer.GetSize()
    assert size.width <= screen.width and size.height <= screen.height


def test_step_export_from_the_window(h_shape_viewer, tmp_path):
    saved, text = h_shape_viewer.export_step(str(tmp_path / "board.step"), True, False)
    assert saved and "board.step" in text
    assert (tmp_path / "board.step").read_text().startswith("ISO-10303-21;")

    saved, text = h_shape_viewer.export_step(str(tmp_path / "no folder" / "board.step"), False, False)
    assert not saved and "no folder" in text


def test_step_options_show_what_makes_the_file_large(app, h_shape_viewer, monkeypatch):
    import viewer_export
    from step_weight import ModelWeight
    asked = []

    def weights(geometry, folder, pcb, wrl):
        asked.append(wrl)
        return [ModelWeight("/lib/usb.step", ["J1"], 30_000_000), ModelWeight("/lib/r.step", ["R1", "R2"], 9_000_000)]
    monkeypatch.setattr(viewer_export, "model_weights", weights)
    with h_shape_viewer.step_options() as options:
        assert options.models.GetValue() and not options.wrl.GetValue()
        assert [os.path.basename(w.path) for w in options.chart.weights] == ["usb.step", "r.step", "Board and stiffeners"]
        assert "About 39." in options.summary.GetLabel() and "3 placed models" in options.summary.GetLabel()
        options.Show()
        wx.Yield()
        options.chart.SetSelection(1)
        event = wx.CommandEvent(wx.wxEVT_LISTBOX, options.chart.GetId())
        event.SetInt(1)
        options.chart.ProcessEvent(event)
        assert "/lib/r.step" in options.details.GetValue() and "R1, R2" in options.details.GetValue()
        click(options.wrl, True)
        assert asked[-1] is True
        click(options.models, False)
        assert len(options.chart.weights) == 1 and not options.wrl.IsEnabled()


def test_angles_are_saved_to_the_board(app, h_shape_viewer, monkeypatch):
    """The board of this test is a text, which stands in for the one open in KiCad."""
    frame, written = h_shape_viewer, []
    board = {"pcb": frame.pcb}
    frame.pcb_filepath = "/nowhere/board.kicad_pcb"
    monkeypatch.setattr(frame, "_read_current_board", lambda: board["pcb"])
    monkeypatch.setattr(frame, "_write_angles", written.extend)
    monkeypatch.setattr(wx, "MessageBox", lambda *args: wx.YES)
    assert not frame.btn_save_angles.IsEnabled()

    before = frame.fold_markers[0].angle_degrees
    frame.fold_sliders[0]._change(before - 12)
    assert frame.btn_save_angles.IsEnabled()
    frame.fold_sliders[0]._change(before)
    assert not frame.btn_save_angles.IsEnabled()

    frame.fold_sliders[0]._change(before - 12)
    monkeypatch.setattr(wx, "MessageBox", lambda *args: wx.NO)
    frame.on_save_angles(None)
    assert written == []
    monkeypatch.setattr(wx, "MessageBox", lambda *args: wx.YES)
    frame.on_save_angles(None)
    assert [c.text for c in written] == [f"{before - 12:g}°"]


def test_leaving_a_field_does_not_round_its_angle(app, h_shape_viewer):
    row = h_shape_viewer.fold_sliders[0]
    row._change(74.6958563)
    row._on_typed(wx.CommandEvent(wx.wxEVT_TEXT_ENTER))
    assert row.get_angle() == 74.6958563


def set_number(control, value):
    control.SetValue(value)
    event = wx.SpinDoubleEvent(wx.wxEVT_SPINCTRLDOUBLE, control.GetId(), value)
    control.ProcessEvent(event)


def problems_listed(frame):
    """Problems in the list of the design checks, or none when the list is hidden."""
    return frame.validation_details.GetValue().splitlines() if frame.validation_details.IsShown() else []


def test_smaller_minimum_radius_gives_fewer_problems(h_shape_viewer):
    frame = h_shape_viewer
    assert any("radius" in line for line in problems_listed(frame))
    build = frame._build_number

    set_number(frame.spin_min_radius, 0.0)

    assert not any("radius" in line for line in problems_listed(frame))
    assert frame._build_number == build, "the 3D view does not depend on the limits"


def test_minimum_radius_is_shown_in_mm(h_shape_viewer):
    frame = h_shape_viewer
    set_number(frame.spin_min_radius, 2.5)
    assert frame.label_min_radius.GetLabel() == f"{2.5 * frame.config.flex_thickness:.2f} mm"


def test_components_in_bends_can_be_ignored(h_shape_viewer):
    frame = h_shape_viewer
    assert any("bend zone" in line for line in problems_listed(frame))
    click(frame.cb_check_components, False)
    assert not any("bend zone" in line for line in problems_listed(frame))


def test_limits_are_kept_for_the_board(h_shape_viewer, tmp_path):
    frame = h_shape_viewer
    frame.pcb_filepath = str(tmp_path / "board.kicad_pcb")
    set_number(frame.spin_min_radius, 3.5)
    click(frame.cb_check_components, False)

    config = FlexConfig.load_for_pcb(frame.pcb_filepath)

    assert config.min_bend_radius_factor == 3.5
    assert config.check_components is False
