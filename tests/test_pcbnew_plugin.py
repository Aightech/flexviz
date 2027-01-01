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
from swig_board import read_open_board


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
