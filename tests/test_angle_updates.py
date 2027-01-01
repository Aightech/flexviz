"""Changing a fold angle must be fast and give the same result as a full rebuild."""

import pytest

import mesh
from fold_math import compute_fold_marker_geometry
from geometry import extract_geometry
from kicad_parser import KiCadPCB
from markers import angles_after_refresh, detect_fold_markers


@pytest.fixture
def h_shape(test_data_dir):
    pcb = KiCadPCB.load(test_data_dir / "h_shape.kicad_pcb")
    return extract_geometry(pcb), detect_fold_markers(pcb)


LAYERS = ["board", "traces", "pads", "components"]


def test_only_visible_layers_are_rebuilt(h_shape):
    board, markers = h_shape
    pre = mesh.precompute_all_layers(board, markers, 4)
    result = mesh.retransform_all_layers(pre, board, markers, num_bend_subdivisions=4,
                                         visibility={"board": True, "pads": True})
    assert set(result) == {"board", "pads"}


@pytest.mark.parametrize("layer", LAYERS)
def test_fast_update_matches_full_rebuild(h_shape, layer):
    board, markers = h_shape
    pre = mesh.precompute_all_layers(board, markers, 4)
    for marker in markers:
        marker.angle_degrees = 25.0

    fast = mesh.retransform_all_layers(pre, board, markers, num_bend_subdivisions=4,
                                       visibility={layer: True})[layer]
    full = mesh.create_board_layer_meshes(board, markers, num_bend_subdivisions=4)[layer]

    assert len(fast.vertices) == len(full.vertices) > 0
    for a, b in zip(fast.vertices, full.vertices):
        assert a == pytest.approx(b, abs=1e-6)


class TestAnglesAfterRefresh:
    def test_board_edit_wins(self):
        assert angles_after_refresh([90, -45], [90, -45], [33, -45]) == [33, -45]

    def test_viewer_change_is_kept_when_the_board_did_not_change(self):
        assert angles_after_refresh([90, -45], [10, -45], [90, -45]) == [10, -45]

    def test_board_edit_wins_over_viewer_change(self):
        assert angles_after_refresh([90], [10], [45]) == [45]

    def test_added_fold_takes_the_board_values(self):
        assert angles_after_refresh([90], [10], [90, 30]) == [90, 30]


@pytest.mark.parametrize("angle,text", [(90, "90°"), (22.5, "22.5°"), (-45, "-45°"), (33.25, "33.25°")])
def test_marker_text_keeps_decimals(angle, text):
    assert compute_fold_marker_geometry((0, 0), (10, 0), angle, 1.0).angle_text == text
