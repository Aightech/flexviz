"""Copying a model file into the export: repeated entries are written once."""

import re

import pytest

from step_boards import board, circle, export
from step_file import StepFile
from step_writer import StepWriter

GEOMETRY = ("CARTESIAN_POINT", "DIRECTION", "VECTOR", "LINE", "AXIS2_PLACEMENT_3D", "CIRCLE", "PLANE", "CYLINDRICAL_SURFACE")


@pytest.fixture
def wasteful(tmp_path):
    """A STEP file where every use of a point, a direction or a curve has its own copy."""
    export(tmp_path, board(circle(105, 55, 1), width=10, height=8))
    step = StepFile(tmp_path / "board.step")
    lines, number = [], max(step.entities)

    def copy(old):
        nonlocal number
        body = step.entities[old]
        if re.match(r"\w+", body) and re.match(r"\w+", body).group() in GEOMETRY:
            number += 1
            new, body = number, re.sub(r"#(\d+)", lambda m: f"#{copy(int(m.group(1)))}", body)
            lines.append(f"#{new}={body};")
            return new
        return old

    for old, body in step.entities.items():
        if re.match(r"\w*", body).group() not in GEOMETRY:
            lines.append(f"#{old}=" + re.sub(r"#(\d+)", lambda m: f"#{copy(int(m.group(1)))}", body) + ";")
    path = tmp_path / "wasteful.step"
    path.write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n" + "\n".join(lines) + "\nENDSEC;\nEND-ISO-10303-21;\n")
    return path


def embedded(tmp_path, source):
    writer = StepWriter()
    writer.add_part(writer.embed_step_file(str(source)), "U1", (0, 0, 0), (0, 0, 1), (1, 0, 0))
    writer.write(str(tmp_path / "out.step"))
    return StepFile(tmp_path / "out.step")


def unfolded(step, number):
    """An entity with everything it refers to written out, so that numbers do not matter."""
    return re.sub(r"#(\d+)", lambda m: unfolded(step, int(m.group(1))), step.entities[number])


def test_repeated_geometry_is_written_once(tmp_path, wasteful):
    before, after = StepFile(wasteful), embedded(tmp_path, wasteful)
    def geometry(step):
        return sum(len(step.of(kind)) for kind in GEOMETRY)
    assert geometry(after) < 0.6 * geometry(before)
    for kind in GEOMETRY:
        bodies = list(after.of(kind).values())
        # the writer adds one origin of its own for each placement
        assert len(bodies) - len(set(bodies)) <= 3, kind


def test_the_shape_stays_the_same(tmp_path, wasteful):
    before, after = StepFile(wasteful), embedded(tmp_path, wasteful)
    assert not after.missing_references() and not after.open_edges()
    for kind in ("VERTEX_POINT", "EDGE_CURVE", "ORIENTED_EDGE", "ADVANCED_FACE", "CLOSED_SHELL", "MANIFOLD_SOLID_BREP"):
        assert sorted(unfolded(after, n) for n in after.of(kind)) == sorted(unfolded(before, n) for n in before.of(kind))


def test_corners_at_the_same_place_stay_separate(tmp_path, wasteful):
    """Two parts that touch have a corner each. Joining those would change the topology."""
    text = wasteful.read_text()
    number, body = next(iter(StepFile(wasteful).of("VERTEX_POINT").items()))
    wasteful.write_text(text.replace("DATA;\n", f"DATA;\n#900001={body};\n", 1))
    assert len(embedded(tmp_path, wasteful).of("VERTEX_POINT")) == len(StepFile(wasteful).of("VERTEX_POINT"))
