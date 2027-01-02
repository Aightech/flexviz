"""Which models make a STEP file large."""

import os

import pytest

from geometry import extract_geometry
from step_boards import board, export
from step_embed import size_when_embedded
from step_weight import board_weight, file_size_text, model_weights


def footprint(model, reference, hide=""):
    return f'''(footprint "P" (layer "F.Cu") (at 110 60) (property "Reference" "{reference}")
      (model "{model}" {hide} (offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0))))'''


@pytest.fixture
def parts(tmp_path):
    """A light and a heavy STEP file."""
    (tmp_path / "part").mkdir()
    export(tmp_path / "part", board(width=2, height=1))
    text = (tmp_path / "part" / "board.step").read_text()
    light, heavy = tmp_path / "light.step", tmp_path / "heavy.step"
    light.write_text(text)
    extra = "".join(f"#{900000 + i}=CARTESIAN_POINT('',(0.,0.,{i}.));\n" for i in range(3000))
    heavy.write_text(text.replace("DATA;\n", "DATA;\n" + extra, 1))
    return light, heavy


def test_the_heaviest_model_comes_first_and_copies_count_once(tmp_path, parts):
    light, heavy = parts
    pcb = board(footprints="".join([footprint(light, "R1"), footprint(heavy, "U1"), footprint(light, "R2"),
                                    footprint(heavy, "U2", "(hide yes)"), footprint("/nowhere/a.step", "U3")]))
    found = model_weights(extract_geometry(pcb), str(tmp_path), pcb)
    assert [(w.path, w.references, w.size) for w in found] == [
        (str(heavy), ["U1"], size_when_embedded(str(heavy))), (str(light), ["R1", "R2"], size_when_embedded(str(light)))]


def test_the_weights_add_up_to_the_file(tmp_path, parts):
    pcb = board(footprints=footprint(parts[1], "U1") + footprint(parts[0], "R1"))
    geometry = extract_geometry(pcb)
    export(tmp_path, pcb, include_models=True)
    expected = board_weight(geometry, []) + sum(w.size for w in model_weights(geometry, str(tmp_path), pcb))
    assert (tmp_path / "board.step").stat().st_size == pytest.approx(expected, rel=0.1)


def test_a_model_that_was_changed_is_weighed_again(tmp_path, parts):
    light, heavy = parts
    pcb = board(footprints=footprint(light, "R1"))
    before, = model_weights(extract_geometry(pcb), str(tmp_path), pcb)
    light.write_text(heavy.read_text())
    os.utime(light, (1, 1))
    after, = model_weights(extract_geometry(pcb), str(tmp_path), pcb)
    assert after.size > 2 * before.size


def test_every_copy_of_a_wrl_model_counts(tmp_path):
    tetra = """Shape { geometry IndexedFaceSet { coord Coordinate { point [%d 0 0, %d 1 0, %d 0 0, %d 0 1] }
        coordIndex [0,2,1,-1, 0,1,3,-1, 1,2,3,-1, 2,0,3,-1] } }"""
    (tmp_path / "a.wrl").write_text("#VRML V2.0 utf8\n" + "".join(tetra % (i, i, i + 1, i) for i in range(0, 200, 2)).replace(" 0 ", " 0.123457 "))
    pcb = board(footprints="".join(footprint(tmp_path / "a.wrl", f"U{i}") for i in range(3)))
    geometry = extract_geometry(pcb)
    assert model_weights(geometry, str(tmp_path), pcb) == []
    weight, = model_weights(geometry, str(tmp_path), pcb, include_wrl=True)
    assert weight.references == ["U0", "U1", "U2"]
    export(tmp_path, pcb, include_models=True, include_wrl_models=True)
    written = (tmp_path / "board.step").stat().st_size - board_weight(geometry, [])
    assert written / 2 < weight.size < written * 2  # a rough estimate, it depends on the mesh


def test_a_board_that_cannot_be_exported_has_no_weight():
    geometry = extract_geometry(board())
    geometry.outline.vertices = []
    assert board_weight(geometry, []) == 0


@pytest.mark.parametrize("size, text", [(900, "1 kB"), (45_300, "45 kB"), (1_370_000, "1.4 MB"), (43_500_000, "43.5 MB")])
def test_size_as_text(size, text):
    assert file_size_text(size) == text
