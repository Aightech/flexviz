"""A STEP model that stands in for a WRL model has to be where the WRL model is."""

import itertools

import pytest

from geometry import extract_geometry
from step_align import shift_to_mesh
from step_boards import board, export
from step_file import StepFile

L_SHAPE = [(0, 0), (4, 0), (4, 1), (1, 1), (1, 3), (0, 3)]


def step_part(path, corners):
    """A STEP file with these corners. Only the corners matter here."""
    lines = []
    for i, corner in enumerate(corners):
        point = ",".join(f"{float(v)}" for v in corner)
        lines.append(f"#{2 * i + 1} = CARTESIAN_POINT ( 'it''s; (a) #1', ( {point} ) ) ;\n#{2 * i + 2}=VERTEX_POINT('',#{2 * i + 1});")
    path.write_text("ISO-10303-21;\nDATA;\n" + "\n".join(lines) + "\nENDSEC;\n")
    return str(path)


def solid(shift=(0, 0, 0)):
    return [tuple(c + s for c, s in zip((x, y, z), shift)) for (x, y), z in itertools.product(L_SHAPE, (0, 0.5))]


def test_a_part_with_another_origin_is_moved_onto_the_mesh(tmp_path):
    path = step_part(tmp_path / "a.step", solid((-61.4, -2.05, -47.17)))
    assert shift_to_mesh(path, solid()) == pytest.approx((61.4, 2.05, 47.17))


def test_a_part_in_the_right_place_stays_there(tmp_path):
    path = step_part(tmp_path / "a.step", solid((0.004, 0, 0)))
    assert shift_to_mesh(path, solid()) == (0, 0, 0)


def test_round_sides_that_reach_further_than_the_corners(tmp_path):
    """The mesh has points all around a cylinder, the STEP file only on its seam."""
    path = step_part(tmp_path / "a.step", solid((5, 0, 0)))
    assert shift_to_mesh(path, solid() + [(-1.5, 1, 0.2)]) == pytest.approx((-5, 0, 0))


def test_detail_that_only_the_step_file_has(tmp_path):
    """Libraries engrave a logo in the STEP file, which has more corners than the part itself."""
    logo = [(0.3 + i * 0.013, 0.3 + i * 0.011, 0.21) for i in range(40)]
    moved = [(x, y, z - 3) for x, y, z in solid() + logo]
    assert shift_to_mesh(step_part(tmp_path / "a.step", moved), solid()) == pytest.approx((0, 0, 3))


def test_another_shape_is_not_moved(tmp_path):
    other = [(x * 1.3, y * 0.7, z) for x, y, z in solid((9, 0, 0))]
    assert shift_to_mesh(step_part(tmp_path / "a.step", other), solid()) == (0, 0, 0)


def test_files_without_corners_are_not_moved(tmp_path):
    assert shift_to_mesh(step_part(tmp_path / "a.step", []), solid()) == (0, 0, 0)
    assert shift_to_mesh(str(tmp_path / "none.step"), solid()) == (0, 0, 0)
    assert shift_to_mesh(step_part(tmp_path / "a.step", solid()), []) == (0, 0, 0)


@pytest.mark.parametrize("layer, expected", [("F.Cu", (110, -60, 0)), ("B.Cu", (110, -60, -0.2))])
def test_the_export_uses_the_place_of_the_wrl(tmp_path, layer, expected):
    """KiCad shows the WRL, so that is where the part was put."""
    (tmp_path / "part").mkdir()
    export(tmp_path / "part", board(width=2, height=1))  # its corner is at (100, -50)
    (tmp_path / "u.step").write_text((tmp_path / "part" / "board.step").read_text())
    points = ", ".join(f"{x / 2.54} {y / 2.54} {z / 2.54}" for x in (0, 2) for y in (-1, 0) for z in (-0.2, 0))
    (tmp_path / "u.wrl").write_text(f"""#VRML V2.0 utf8
      Shape {{ geometry IndexedFaceSet {{ coord Coordinate {{ point [{points}] }} coordIndex [0,1,2,-1, 5,6,7,-1, 3,4,5,-1] }} }}""")
    pcb = board(footprints=f'''(footprint "P" (layer "{layer}") (at 110 60) (property "Reference" "U1")
      (model "{tmp_path / 'u.wrl'}" (offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0))))''')
    step = export(tmp_path, pcb, include_models=True)
    assert extract_geometry(pcb).components[0].layer == layer
    # The part file has its corner at (100, -50), and that corner has to be at the footprint
    place = placement_of(step, "U1")
    turn = 1 if layer == "F.Cu" else -1
    assert (place[0] + 100, place[1] - 50 * turn, place[2]) == pytest.approx(expected)


def placement_of(step: StepFile, name):
    """Where the origin of a part is put."""
    usage, = [n for n, t in step.of("NEXT_ASSEMBLY_USAGE_OCCURRENCE").items() if f"'{name}'" in t]
    shape, = [n for n, t in step.of("PRODUCT_DEFINITION_SHAPE").items() if usage in step.references(t)]
    link, = [t for t in step.of("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION").values() if shape in step.references(t)]
    relation = step.entities[step.references(link)[0]]
    transform, = [n for n in step.references(relation) if step.entities[n].startswith("ITEM_DEFINED_TRANSFORMATION")]
    target = step.references(step.entities[transform])[-1]
    return step.points(step.references(step.entities[target])[0])[0]
