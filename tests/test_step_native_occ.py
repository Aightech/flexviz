"""Opens files of the built-in STEP export with Open CASCADE, as CAD programs do."""

import pytest

pytest.importorskip("build123d")

from build123d import Box, Cylinder, Pos, export_step

from geometry import extract_geometry
from kicad_parser import KiCadPCB
from markers import detect_fold_markers
from ocp_compat import BRepGProp, GProp_GProps, TopAbs_SOLID, TopExp_Explorer, kernel_module
from polygon_ops import signed_area
from step_boards import THICKNESS, bent_volume, board, circle, export, fold, slot
from step_export import board_to_step_native
from test_step_export_ocp import BRepCheck_Analyzer, read, volume

PI = 3.141592653589793


def solids(shape):
    explorer, found = TopExp_Explorer(shape, TopAbs_SOLID), []
    while explorer.More():
        found.append(explorer.Current())
        explorer.Next()
    return found


def centre(shape):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    point = props.CentreOfMass()
    return point.X(), point.Y(), point.Z()


@pytest.mark.parametrize("angle", [90, -90, 180, 5])
def test_folded_board_with_round_holes_has_the_exact_volume(tmp_path, angle):
    shapes = [circle(108, 60, 3), circle(120, 60, 1), circle(122, 55, 0.5), slot(130, 60, 6, 1)]
    export(tmp_path, board(*shapes), [fold(120, angle)])
    shape = read(tmp_path / "board.step")
    (solid,) = solids(shape)
    assert BRepCheck_Analyzer(shape).IsValid()

    crossing = PI * 0.25 / 2  # the hole on the fold line lies half in the bend
    flat = 20 * 36 - PI * 9 - crossing - (6 * 2 + PI)
    bend = 20 * 4 - PI - crossing
    assert volume(solid) == pytest.approx(flat * THICKNESS + bent_volume(bend, angle), rel=1e-5)


@pytest.mark.parametrize("name", ["rectangle", "with_fold", "h_shape", "h_shape_simple", "neubondV4_simple"])
def test_boards_are_one_valid_solid(test_data_dir, tmp_path, name):
    pcb = KiCadPCB.load(test_data_dir / f"{name}.kicad_pcb")
    geometry = extract_geometry(pcb)
    path = tmp_path / "board.step"
    assert board_to_step_native(geometry, detect_fold_markers(pcb), str(path), pcb=pcb)
    shape = read(path)
    assert len(solids(shape)) == 1 and BRepCheck_Analyzer(shape).IsValid()
    area = abs(signed_area(geometry.outline.vertices)) - sum(abs(signed_area(c.vertices)) for c in geometry.cutouts)
    assert volume(shape) == pytest.approx(area * geometry.thickness, rel=0.02)


def test_models_with_several_parts_keep_their_shape(tmp_path):
    """A model file can be an assembly of its own. Its parts must stay where they belong."""
    model = tmp_path / "part.step"
    export_step(Pos(0, 0, 1) * Box(2, 1, 2) + Pos(0.5, 0, 2.5) * Cylinder(0.2, 1), str(model))
    footprints = "".join(f'''(footprint "P" (layer "{layer}") (at {x} 60 {turn}) (property "Reference" "U{x}")
        (model "{model}" (offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0))))'''
                         for x, turn, layer in [(105, 0, "F.Cu"), (110, 90, "F.Cu"), (132, 0, "B.Cu")])
    export(tmp_path, board(footprints=footprints), [fold(120, 90)], include_models=True)
    parts = sorted(solids(read(tmp_path / "board.step")), key=volume)[:-1]
    assert len(parts) == 3 and all(volume(p) == pytest.approx(4 + PI * 0.04, rel=1e-3) for p in parts)
    assert max(centre(p)[0] for p in parts) == pytest.approx(132, abs=0.02)  # this side stays flat


@pytest.mark.parametrize("unit, size", [("MM", 1), ("IN", 25.4)])
def test_the_unit_of_a_model_is_kept(tmp_path, unit, size):
    from build123d import Unit
    model = tmp_path / "part.step"
    export_step(Box(1, 1, 1), str(model), unit=getattr(Unit, unit))
    footprints = f'''(footprint "P" (layer "F.Cu") (at 110 60) (property "Reference" "U1")
        (model "{model}" (offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0))))'''
    export(tmp_path, board(footprints=footprints), include_models=True)
    alone = volume(read(model))
    assert alone == pytest.approx(size ** 3, rel=1e-3)
    assert volume(read(tmp_path / "board.step")) == pytest.approx(40 * 20 * THICKNESS + alone, rel=1e-3)
