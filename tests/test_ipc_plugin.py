"""The IPC plugin, run against a real headless KiCad (kicad-cli api-server, KiCad 11)."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

import fold_math
from kicad_parser import KiCadPCB
from markers import detect_fold_markers

PLUGIN_DIR = Path(fold_math.__file__).parent

kipy = pytest.importorskip("kipy")
pytest.importorskip("wx")


def has_api_server():
    if not shutil.which("kicad-cli"):
        return False
    return "api-server" in subprocess.run(["kicad-cli", "--help"], capture_output=True, text=True).stdout


if not has_api_server():
    pytest.skip("needs kicad-cli with api-server (KiCad 11)", allow_module_level=True)


@pytest.fixture
def server(tmp_path, rectangle_pcb_path, monkeypatch):
    """A headless KiCad with a copy of the test board open; yields the board's path."""
    path = tmp_path / "board.kicad_pcb"
    text = rectangle_pcb_path.read_text()
    layer = '(46 "User.1" user)'
    assert layer in text
    path.write_text(text.replace(layer, layer + '(52 "User.3" user)'))
    socket = tmp_path / "api.sock"
    process = subprocess.Popen(["kicad-cli", "api-server", "--socket", str(socket), str(path)])
    deadline = time.time() + 20
    while not socket.exists():
        assert process.poll() is None and time.time() < deadline, "api-server did not start"
        time.sleep(0.1)
    monkeypatch.setenv("KICAD_API_SOCKET", f"ipc://{socket}")
    time.sleep(0.5)
    assert process.poll() is None, "api-server could not load the board"
    yield path
    process.terminate()
    process.wait(10)


def connect():
    """Connect, allowing the server a moment to finish loading the board."""
    for attempt in range(40):
        try:
            return kipy.KiCad().get_board()
        except Exception:
            if attempt == 39:
                raise
            time.sleep(0.25)


def test_board_path_is_complete(server):
    from ipc_common import board_file_path
    assert board_file_path(connect()) == str(server)


def add_fold(board, layer):
    from config import FlexConfig
    from ipc_create_fold import create_marker, marker_layer
    geom = fold_math.compute_fold_marker_geometry((120, 95), (120, 155), 22.5, 2.0)
    return geom, create_marker(board, geom, marker_layer(board, FlexConfig(marker_layer=layer)))


def test_created_fold_is_detected_on_the_chosen_layer(server):
    board = connect()
    _, created = add_fold(board, "User.3")

    fold, = detect_fold_markers(KiCadPCB.parse(board.get_as_string()), layer="User.3")
    assert len(created) == 3
    assert fold.angle_degrees == 22.5
    assert fold.radius == pytest.approx(2.0, abs=1e-3)


def test_angle_is_readable_next_to_the_fold(server):
    from kipy.util.units import to_mm
    board = connect()
    geom, _ = add_fold(board, "User.1")

    leader, = board.get_dimensions()
    position = leader.text.position
    assert (to_mm(position.x), to_mm(position.y)) == pytest.approx(geom.dim_end)
    assert leader.line_thickness > 0
    assert leader.arrow_length > 0


def test_layer_missing_from_the_board_is_refused(server):
    """KiCad silently drops items drawn on a layer that is not enabled."""
    with pytest.raises(ValueError, match="User.7.*not enabled"):
        add_fold(connect(), "User.7")


@pytest.mark.skipif(not os.environ.get("FLEXVIZ_GUI_TESTS"), reason="opens a window")
def test_viewer_script_opens_its_window(server):
    connect()
    process = subprocess.Popen([sys.executable, str(PLUGIN_DIR / "ipc_open_viewer.py")],
                               stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            assert process.poll() is None, process.stderr.read()
            windows = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True).stdout
            if "Flex PCB Viewer" in windows:
                return
            time.sleep(0.25)
        raise AssertionError("no viewer window appeared")
    finally:
        process.kill()
        process.wait()


def test_angles_are_written_to_the_open_board(server):
    from ipc_common import write_angles
    from save_angles import AngleChange
    board = connect()
    _, created = add_fold(board, "User.3")
    leader = next(item for item in created if hasattr(item, "override_text"))

    write_angles(board, [AngleChange(leader.id.value, "45.5°", ""), AngleChange(None, "a=30", "", (120.0, 100.0), "User.3")])
    pcb = KiCadPCB.parse(board.get_as_string())
    assert detect_fold_markers(pcb, "User.3")[0].angle_degrees == 45.5
    text = next(t for t in pcb.get_layer_texts("User.3") if t["text"] == "a=30")
    assert (text["x"], text["y"]) == (120, 100)

    write_angles(board, [AngleChange(text["id"], "a=60", "")])
    assert "a=60" in [t["text"] for t in KiCadPCB.parse(board.get_as_string()).get_layer_texts("User.3")]

    with pytest.raises(ValueError, match="Refresh"):
        write_angles(board, [AngleChange(leader.id.value, "1°", ""), AngleChange("gone", "1°", "")])
    assert detect_fold_markers(KiCadPCB.parse(board.get_as_string()), "User.3")[0].angle_degrees == 45.5
