"""The classic plugin, run against KiCad's real pcbnew module (KiCad 7 to 10)."""

import importlib
import os
import shutil

import pytest

pcbnew = pytest.importorskip("pcbnew")

from config import FlexConfig
from fold_placer import FoldMarkerCreator, mm_to_iu
from kicad_parser import KiCadPCB
from markers import detect_fold_markers
from save_angles import AngleChange
from swig_board import read_open_board, write_angles


@pytest.fixture
def board_path(tmp_path, rectangle_pcb_path):
    path = tmp_path / "board.kicad_pcb"
    shutil.copy(rectangle_pcb_path, path)
    return path


def add_fold(board, angle=90, radius=1.0):
    return FoldMarkerCreator(board).create_fold_marker(
        (mm_to_iu(120), mm_to_iu(95)), (mm_to_iu(120), mm_to_iu(155)), angle, radius)


class OpenBoard:
    """pcbnew with a board open, as inside the PCB editor."""

    SaveBoard = staticmethod(pcbnew.SaveBoard)

    def __init__(self, board):
        self.GetBoard = lambda: board


def test_created_fold_is_detected_with_its_exact_values(board_path):
    board = pcbnew.LoadBoard(str(board_path))
    add_fold(board, angle=22.5, radius=2.0)

    fold, = detect_fold_markers(read_open_board(OpenBoard(board), str(board_path)))

    assert fold.angle_degrees == 22.5
    assert fold.radius == pytest.approx(2.0, abs=1e-3)


def test_fold_made_from_a_line_on_the_marker_layer_keeps_its_radius(board_path):
    """The user guide says to draw that line on User.1, where it stays."""
    board = pcbnew.LoadBoard(str(board_path))
    line = pcbnew.PCB_SHAPE(board)
    line.SetShape(pcbnew.SHAPE_T_SEGMENT)
    line.SetStart(pcbnew.VECTOR2I(mm_to_iu(120), mm_to_iu(95)))
    line.SetEnd(pcbnew.VECTOR2I(mm_to_iu(120), mm_to_iu(155)))
    line.SetLayer(pcbnew.User_1)
    board.Add(line)
    add_fold(board, angle=190, radius=1.28)

    fold, = detect_fold_markers(read_open_board(OpenBoard(board), str(board_path)))

    assert fold.radius == pytest.approx(1.28, abs=1e-3)


def test_fold_is_drawn_on_the_configured_layer(board_path):
    FlexConfig(marker_layer="User.3").save_for_pcb(board_path)
    board = pcbnew.LoadBoard(str(board_path))
    board.SetEnabledLayers(board.GetEnabledLayers().AddLayer(pcbnew.User_3))
    assert {item.GetLayer() for item in add_fold(board)} == {pcbnew.User_3}


def test_layer_missing_from_the_board_is_refused(board_path):
    """KiCad silently drops items drawn on a layer that is not enabled."""
    FlexConfig(marker_layer="User.7").save_for_pcb(board_path)
    board = pcbnew.LoadBoard(str(board_path))
    with pytest.raises(ValueError, match="User.7.*not enabled"):
        add_fold(board)


def test_reading_the_open_board_leaves_the_file_alone(board_path):
    board = pcbnew.LoadBoard(str(board_path))
    before = board_path.read_bytes()
    files = sorted(board_path.parent.iterdir())
    add_fold(board)

    pcb = read_open_board(OpenBoard(board), str(board_path))

    assert len(detect_fold_markers(pcb)) == 1
    assert board_path.read_bytes() == before
    assert sorted(board_path.parent.iterdir()) == files


def test_package_registers_both_buttons(monkeypatch):
    registered = []
    # The real register() needs the PCB editor to be running
    monkeypatch.setattr(pcbnew.ActionPlugin, "register", lambda self: registered.append(self))

    importlib.import_module("com_github_aightech_flexviz")

    for action in registered:
        action.defaults()
    assert [a.name for a in registered] == ["Create Fold", "Open Fold Viewer"]
    assert all(os.path.exists(a.icon_file_name) for a in registered)


def test_angles_are_written_to_the_open_board(board_path):
    board = pcbnew.LoadBoard(str(board_path))
    _, _, leader = add_fold(board)
    label = pcbnew.PCB_TEXT(board)
    label.SetText("a=30")
    label.SetLayer(pcbnew.User_1)
    board.Add(label)

    write_angles(pcbnew, board, [
        AngleChange(leader.m_Uuid.AsString(), "45.5°", ""), AngleChange(label.m_Uuid.AsString(), "a=60", ""),
        AngleChange(None, "b=10", "", (120.0, 100.0), "User.1")])

    pcb = read_open_board(OpenBoard(board), str(board_path))
    fold, = detect_fold_markers(pcb)
    assert fold.angle_degrees == 45.5
    texts = {t["text"]: (t["x"], t["y"]) for t in pcb.get_layer_texts("User.1")}
    assert "a=60" in texts and texts["b=10"] == (120, 100)


def test_nothing_is_written_when_a_marker_is_gone(board_path):
    board = pcbnew.LoadBoard(str(board_path))
    _, _, leader = add_fold(board)
    with pytest.raises(ValueError, match="Refresh"):
        write_angles(pcbnew, board, [AngleChange(leader.m_Uuid.AsString(), "45°", ""), AngleChange("gone", "1°", "")])
    assert leader.GetOverrideText() == "90°"
