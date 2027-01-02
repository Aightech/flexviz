"""Design checks and their limits."""

import pytest

from config import FlexConfig
from geometry import extract_geometry
from step_boards import board, fold
from validation import check_bend_radius, get_fold_radius_status, validate_design


@pytest.mark.parametrize("factor, severity, status", [
    (6.0, "error", "red"),       # radius is 2 x thickness
    (3.0, "warning", "yellow"),
    (0.0, None, "green"),
])
def test_radius_is_compared_with_the_chosen_minimum(factor, severity, status):
    bend = fold(120, angle=180, width=2 * 0.2 * 3.14159265)
    config = FlexConfig(flex_thickness=0.2, min_bend_radius_factor=factor)
    assert [w.severity for w in check_bend_radius([bend], config)] == ([severity] if severity else [])
    assert get_fold_radius_status(bend, config) == status


@pytest.mark.parametrize("wanted", [True, False])
def test_components_in_bends_are_reported_when_wanted(wanted):
    part = '''(footprint "part" (layer "F.Cu") (at 120 60) (property "Reference" "R1")
        (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu")))'''
    geometry = extract_geometry(board(footprints=part))
    config = FlexConfig(min_bend_radius_factor=0, check_components=wanted)
    found = validate_design([fold(120)], geometry, [], config).get_by_category("component")
    assert len(found) == (1 if wanted else 0)


def test_settings_file_of_an_older_version_checks_components():
    assert FlexConfig.from_dict({"min_bend_radius_factor": 4}).check_components is True


def test_limits_survive_saving():
    config = FlexConfig(min_bend_radius_factor=3.5, check_components=False)
    assert FlexConfig.from_dict(config.to_dict()) == config
