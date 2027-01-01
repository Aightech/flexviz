"""Which angle a fold has after a refresh, and the text of a new marker."""

import pytest

from fold_math import compute_fold_marker_geometry
from markers import angles_after_refresh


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
