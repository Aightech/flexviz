"""What the built-in STEP export writes: one exact solid, and every part in its place."""

import math

import numpy as np
import pytest

from geometry import extract_geometry
from model_layer import model_matrix
from step_boards import THICKNESS, board, circle, export, fold, slot
from step_export import board_to_step_native
from step_file import StepFile
from step_models import _compute_component_placement, describe_left_out, models_not_exported
from planar_subdivision import split_board_into_regions
from stiffener import StiffenerRegion


# -- the board ------------------------------------------------------------------------------

def test_a_round_hole_stays_round(tmp_path):
    step = export(tmp_path, board(circle(110, 60, 3)))
    assert step.radii("CYLINDRICAL_SURFACE") == {3.0: 2}
    assert len(step.of("ADVANCED_FACE")) == 6 + 2


def test_a_drilled_hole_stays_round(tmp_path):
    hole = '''(footprint "H" (layer "F.Cu") (at 110 60)
      (pad "1" thru_hole circle (at 2 0) (size 3 3) (drill 1.5) (layers "*.Cu")))'''
    step = export(tmp_path, board(footprints=hole), [fold(125)])
    assert step.radii("CYLINDRICAL_SURFACE")[0.75] == 2


def test_the_ends_of_a_slot_stay_round(tmp_path):
    step = export(tmp_path, board(slot(110, 60, 6, 1)))
    assert step.radii("CYLINDRICAL_SURFACE") == {1.0: 2}
    assert len(step.of("ADVANCED_FACE")) == 6 + 4


def test_a_hole_cut_by_a_fold_line_stays_round_on_the_flat_side(tmp_path):
    step = export(tmp_path, board(circle(118, 60, 2)), [fold(120, 90)])
    assert step.radii("CYLINDRICAL_SURFACE")[2.0] == 1


@pytest.mark.parametrize("angle", [90, -90, 180, 5])
def test_a_folded_board_is_one_solid(tmp_path, angle):
    step = export(tmp_path, board(), [fold(112, angle), fold(128, -angle)])
    assert len(step.of("MANIFOLD_SOLID_BREP")) == 1
    assert len(step.of("ADVANCED_FACE")) == 5 * 4 + 2  # no walls between the five regions


def test_a_hole_in_a_bend_is_a_hole(tmp_path):
    without, with_hole = (export(tmp_path, board(*shapes), [fold(120)]) for shapes in ([], [circle(120, 60, 1)]))
    assert len(with_hole.of("ADVANCED_FACE")) == len(without.of("ADVANCED_FACE")) + 2
    assert not without.of("B_SPLINE_SURFACE_WITH_KNOTS") and len(with_hole.of("B_SPLINE_SURFACE_WITH_KNOTS")) == 2


def test_a_fold_at_zero_degrees_is_flat(tmp_path):
    step = export(tmp_path, board(), [fold(120, 0)])
    assert not step.of("CYLINDRICAL_SURFACE")
    assert {round(z, 6) for _, _, z in step.points()} == {0.0, -THICKNESS}


def test_the_board_is_not_mirrored(tmp_path):
    """KiCad's Y axis points down, the one of CAD programs up."""
    step = export(tmp_path, board())
    xs, ys, _ = zip(*(p for p in step.points() if any(p)))
    assert (min(xs), max(xs), min(ys), max(ys)) == (100, 140, -70, -50)


def test_a_bend_tighter_than_the_board_is_reported(tmp_path, capsys):
    pcb = board()
    assert not board_to_step_native(extract_geometry(pcb), [fold(120, -180, width=0.3)], str(tmp_path / "x.step"))
    assert "-180" in capsys.readouterr().out and not (tmp_path / "x.step").exists()


# -- stiffeners --------------------------------------------------------------------------------

def stiffeners_of(pcb, side="bottom"):
    from config import FlexConfig
    from stiffener import extract_stiffeners
    config = FlexConfig()
    config.stiffener_thickness = 0.4
    config.stiffener_layer_top = "User.2" if side == "top" else ""
    config.stiffener_layer_bottom = "User.2" if side == "bottom" else ""
    return extract_stiffeners(pcb, config)


def test_a_round_stiffener_with_a_round_hole_stays_round(tmp_path):
    pcb = board(circle(110, 60, 5, "User.2"), circle(110, 60, 2, "User.2"))
    step = export(tmp_path, pcb, [fold(125)], stiffeners=stiffeners_of(pcb))
    assert step.radii("CYLINDRICAL_SURFACE")[5.0] == 2
    assert step.radii("CYLINDRICAL_SURFACE")[2.0] == 2


@pytest.mark.parametrize("side, heights", [("top", {0.0, 0.4}), ("bottom", {-0.2, -0.6})])
def test_a_stiffener_lies_on_the_board(tmp_path, side, heights):
    pcb = board(circle(110, 60, 5, "User.2"))
    step = export(tmp_path, pcb, stiffeners=stiffeners_of(pcb, side))
    solid = max(step.of("MANIFOLD_SOLID_BREP"))
    assert {round(z, 6) for _, _, z in step.points(solid)} == heights


def test_a_stiffener_around_a_hole_of_the_board_is_kept(tmp_path):
    pcb = board(circle(110, 60, 3), circle(110, 60, 6, "User.2"), circle(110, 60, 3, "User.2"))
    step = export(tmp_path, pcb, [fold(125)], stiffeners=stiffeners_of(pcb))
    assert len(step.of("MANIFOLD_SOLID_BREP")) == 2


def test_small_gaps_between_the_segments_of_a_stiffener_do_not_matter(tmp_path):
    outline = [(105, 55), (115, 55), (115.002, 65), (105, 65)]
    segments = [dict(type="line", start=(105, 55), end=(115, 55)),
                dict(type="arc", start=(115.001, 55.001), mid=(120, 60), end=(115.002, 65), center=None, radius=0),
                dict(type="line", start=(115, 65), end=(105, 65)), dict(type="line", start=(105, 65), end=(105, 55))]
    part = StiffenerRegion(outline=outline, cutouts=[], layer="User.2", thickness=0.4, side="bottom", segments=segments)
    step = export(tmp_path, board(), stiffeners=[part])
    assert len(step.of("CYLINDRICAL_SURFACE")) == 1


# -- 3D models -----------------------------------------------------------------------------------

def footprint(model, reference="U1", at="110 60 30", layer="F.Cu", offset="0 0 0", rotate="0 0 0"):
    return f'''(footprint "P" (layer "{layer}") (at {at}) (property "Reference" "{reference}")
      (model "{model}" (offset (xyz {offset})) (scale (xyz 1 1 1)) (rotate (xyz {rotate}))))'''


@pytest.fixture
def part(tmp_path):
    """A STEP file of its own, with one box."""
    path = tmp_path / "part;'#1.step"
    (tmp_path / "part").mkdir()
    export(tmp_path / "part", board(width=2, height=1))
    path.write_text((tmp_path / "part" / "board.step").read_text())
    return path


def test_every_copy_of_a_model_is_placed(tmp_path, part):
    parts = "".join(footprint(part, f"U{i}", f"{105 + 4 * i} 60") for i in range(5))
    step = export(tmp_path, board(footprints=parts), [fold(125)], include_models=True)
    placed = dict(step.placed_parts())
    assert {f"U{i}" for i in range(5)} <= set(placed)
    assert all(product and product.startswith("PRODUCT_DEFINITION(") for product in placed.values())
    assert len(step.of("MANIFOLD_SOLID_BREP")) == 2  # the board, and the model once


def test_models_that_cannot_be_exported_are_listed(tmp_path, part):
    (tmp_path / "only.wrl").write_text("#VRML V2.0 utf8")
    pcb = board(footprints=footprint(part) + footprint("/nowhere/a.step", "U2") + footprint(tmp_path / "only.wrl", "U3"))
    missing = models_not_exported(extract_geometry(pcb), str(tmp_path), pcb)
    assert [(ref, path, why) for ref, path, why in missing] == [
        ("U2", "/nowhere/a.step", "not found"), ("U3", str(tmp_path / "only.wrl"), "no STEP file")]
    assert len(models_not_exported(extract_geometry(pcb), str(tmp_path), pcb, include_wrl=True)) == 1


@pytest.mark.parametrize("layer", ["F.Cu", "B.Cu"])
@pytest.mark.parametrize("rotate", ["0 0 0", "90 0 0", "0 90 0", "0 0 90", "20 30 40"])
def test_models_are_turned_like_in_kicad(layer, rotate):
    pcb = board(footprints=footprint("x.step", at="110 60 25", layer=layer, offset="1 2 3", rotate=rotate))
    geometry = extract_geometry(pcb)
    component, = geometry.components
    origin, z, x = _compute_component_placement(component, component.models[0], geometry.thickness, [])
    expected = model_matrix(component, component.models[0], geometry.thickness)
    assert np.allclose(np.column_stack([x, z, origin]), expected[:3, [0, 2, 3]])


def test_a_part_beside_the_board_moves_with_it():
    """A connector can have its origin outside the board edge, or in a hole."""
    geometry = extract_geometry(board(footprints="".join(footprint("x.step", at=f"{x} 60") for x in (98, 142))))
    regions = split_board_into_regions(geometry.outline.vertices, [], [fold(120, 90)])
    upright = [_compute_component_placement(c, c.models[0], geometry.thickness, regions)[1][2]
               for c in geometry.components]
    assert sorted(upright) == pytest.approx([0, 1])  # one half of the board stays flat, the other stands up


def test_a_part_on_a_bend_follows_the_bend():
    pcb = board(footprints=footprint("x.step", at="120 60"))
    geometry = extract_geometry(pcb)
    regions = split_board_into_regions(geometry.outline.vertices, [], [fold(120, 90)])
    component, = geometry.components
    _, z, _ = _compute_component_placement(component, component.models[0], geometry.thickness, regions)
    assert z[2] == pytest.approx(math.cos(math.radians(45)))


def test_wrl_models_are_placed_when_asked(tmp_path):
    path = tmp_path / "tetra.wrl"
    path.write_text("""#VRML V2.0 utf8
      Shape { geometry IndexedFaceSet { coord Coordinate { point [0 0 0, 1 0 0, 0 1 0, 0 0 1] }
        coordIndex [0,2,1,-1, 0,1,3,-1, 1,2,3,-1, 2,0,3,-1] } }""")
    step = export(tmp_path, board(footprints=footprint(path, at="110 60")), include_models=True, include_wrl_models=True)
    solid = max(step.of("MANIFOLD_SOLID_BREP"))
    xs, ys, zs = zip(*step.points(solid))
    size = 2.54  # WRL files for KiCad are in tenths of an inch
    assert min(xs) == pytest.approx(110) and max(xs) == pytest.approx(110 + size)
    assert min(ys) == pytest.approx(-60) and max(ys) == pytest.approx(-60 + size)
    assert max(zs) == pytest.approx(size)


def test_the_user_is_told_which_models_are_missing():
    assert describe_left_out([]) == ""
    text = describe_left_out([(f"R{i}", "/lib/a.wrl", "not found") for i in range(6)] + [("U1", "b.wrl", "no STEP file")])
    assert "7 models" in text and "a.wrl (not found): R0, R1, R2, R3 ..." in text and "b.wrl (no STEP file): U1" in text
    many = describe_left_out([("R1", f"{i}.wrl", "not found") for i in range(20)])
    assert "and 12 more files" in many
