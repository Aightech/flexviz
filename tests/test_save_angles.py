"""Writing the angles of the viewer back to the board."""

import pytest

from kicad_parser import KiCadPCB
from markers import detect_fold_markers, named_angles
from save_angles import angle_changes


def fold(x, text, item="d"):
    return f'''
      (gr_line (start {x} 0) (end {x} 20) (stroke (width 0.1) (type dot)) (layer "User.1"))
      (gr_line (start {x + 2} 0) (end {x + 2} 20) (stroke (width 0.1) (type dot)) (layer "User.1"))
      (dimension (type leader) (layer "User.1") (uuid "{item}{x}") (pts (xy {x + 1} 10) (xy {x + 1} 15))
        (gr_text "{text}" (at {x + 1} 15) (layer "User.1") (uuid "{item}{x}")))'''


def text(value, item="t1", layer="User.1"):
    return f'(gr_text "{value}" (at 1 2) (layer "{layer}") (uuid "{item}"))'


def changes(*items, angles=None, names=None):
    """Changes after setting folds {index: angle} and names {name: angle} in the viewer."""
    pcb = KiCadPCB.parse(f'(kicad_pcb {" ".join(items)})')
    markers = detect_fold_markers(pcb)
    shown_names = {**named_angles(pcb, markers), **(names or {})}
    from markers import angle_from_names
    shown = [angle_from_names(m.angle_label, shown_names) if m.angle_label else m.angle_degrees for m in markers]
    for index, angle in (angles or {}).items():
        shown[index] = angle
    return angle_changes(pcb, markers, shown, shown_names)


def written(found):
    return [(c.item_id, c.text) for c in found]


def test_nothing_to_save_when_nothing_changed():
    assert changes(fold(10, "90°"), fold(20, "2*a"), text("a = 30")) == []


@pytest.mark.parametrize("angle, expected", [(45, "45°"), (-12.5, "-12.5°"), (74.6958563, "74.695856°"), (0, "0°"), (-0.0, "0°")])
def test_a_fold_gets_its_new_number(angle, expected):
    assert written(changes(fold(10, "90°"), fold(20, "15"), angles={0: angle})) == [("d10", expected)]


@pytest.mark.parametrize("before, after", [
    ("a=30", "a=-60.5"), ("a = 30°", "a = -60.5°"), ("  a =+30.25 ", "  a =-60.5 ")])
def test_a_named_angle_changes_only_its_own_text(before, after):
    """The folds keep following the name."""
    assert written(changes(fold(10, "a"), fold(20, "2*a"), text(before), text("b=5", "t2"), names={"a": -60.5})) == [("t1", after)]


def test_all_texts_that_give_a_name_its_value_change():
    found = changes(fold(10, "a"), text("a=30"), text("a=30", "t2"), text("a=30", "t3", "User.2"), names={"a": 10})
    assert written(found) == [("t1", "a=10"), ("t2", "a=10")]


def test_a_fold_that_was_changed_on_its_own_stops_following_its_name():
    change, = changes(fold(10, "a"), fold(20, "a"), text("a=30"), angles={1: 50})
    assert (change.item_id, change.text) == ("d20", "50°")
    assert "Fold 2" in change.description and "no longer follows a" in change.description


def test_a_fold_keeps_following_when_only_its_name_changed():
    found = changes(fold(10, "a"), fold(20, "a"), text("a=30"), names={"a": 40}, angles={1: 50})
    assert written(found) == [("t1", "a=40"), ("d20", "50°")]


def test_a_name_without_a_value_on_the_board_gets_a_text():
    change, = changes(fold(10, "a"), names={"a": 40})
    assert (change.item_id, change.text) == (None, "a=40")
    assert change.position == (11, 10)
    assert change.layer == "User.1"


def test_boards_from_kicad_7_have_another_kind_of_id():
    old = fold(10, "90°").replace("uuid", "tstamp")
    assert written(changes(old, angles={0: 45})) == [("d10", "45°")]


def test_saved_angles_are_read_back_the_same():
    change, = changes(fold(10, "90°"), angles={0: 12.345678})
    marker, = detect_fold_markers(KiCadPCB.parse(f"(kicad_pcb {fold(10, change.text)})"))
    assert marker.angle_degrees == 12.345678
