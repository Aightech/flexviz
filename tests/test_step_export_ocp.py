"""The build123d/OCP backend must write closed solids, not open shells."""

import pytest

pytest.importorskip("build123d")

from build123d import Box, export_step

from ocp_compat import BRepGProp, GProp_GProps, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID, TopExp_Explorer, kernel_module
from geometry import ComponentGeometry, Model3DGeometry, extract_geometry
from kicad_parser import KiCadPCB
from markers import detect_fold_markers
from step_export import board_to_step_native
from step_export_ocp import board_to_step_ocp
from stiffener import StiffenerRegion

BRepCheck_Analyzer = kernel_module("BRepCheck").BRepCheck_Analyzer
STEPControl_Reader = kernel_module("STEPControl").STEPControl_Reader


def count(shape, kind):
    explorer, n = TopExp_Explorer(shape, kind), 0
    while explorer.More():
        n += 1
        explorer.Next()
    return n


def read(path):
    reader = STEPControl_Reader()
    reader.ReadFile(str(path))
    reader.TransferRoots()
    return reader.OneShape()


def export(path, out, exporter):
    pcb = KiCadPCB.load(path)
    assert exporter(extract_geometry(pcb), detect_fold_markers(pcb), str(out), pcb=pcb)
    return read(out)


def volume(shape):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return props.Mass()


@pytest.mark.parametrize("name", ["rectangle", "with_fold", "h_shape", "h_shape_simple", "neubondV4_simple"])
def test_export_is_a_valid_solid_with_the_right_volume(test_data_dir, tmp_path, name):
    board = test_data_dir / f"{name}.kicad_pcb"
    shape = export(board, tmp_path / "ocp.step", board_to_step_ocp)
    native = export(board, tmp_path / "native.step", board_to_step_native)

    assert count(shape, TopAbs_SOLID) >= 1
    assert BRepCheck_Analyzer(shape).IsValid()
    assert volume(shape) == pytest.approx(volume(native), rel=0.02)


@pytest.mark.parametrize("bbox_models", [False, True])
def test_export_with_a_component_model_and_a_stiffener(test_data_dir, tmp_path, bbox_models):
    """Each model is placed on the board and each stiffener is its own solid."""
    model = tmp_path / "part.step"
    export_step(Box(2, 1, 1), str(model))

    pcb = KiCadPCB.load(test_data_dir / "with_fold.kicad_pcb")
    geometry = extract_geometry(pcb)
    xs, ys = zip(*geometry.outline.vertices)
    x, y = min(xs) + 3, min(ys) + 3
    geometry.components = [ComponentGeometry(
        reference=f"U{i}", value="", center=(x + 3 * i, y), angle=0, bounding_box=None, pads=[],
        layer="F.Cu", models=[Model3DGeometry(path=str(model))]) for i in range(2)]
    stiffener = StiffenerRegion(
        outline=[(x, y), (x + 4, y), (x + 4, y + 4), (x, y + 4)], cutouts=[],
        layer="User.2", thickness=0.2, side="bottom")

    out = tmp_path / "board.step"
    assert board_to_step_ocp(geometry, detect_fold_markers(pcb), str(out), pcb=pcb,
                             stiffeners=[stiffener], include_models=True, bbox_models=bbox_models)

    shape = read(out)
    assert count(shape, TopAbs_SOLID) == 4  # board, stiffener and the model twice
    board_only = export(test_data_dir / "with_fold.kicad_pcb", tmp_path / "b.step", board_to_step_ocp)
    assert volume(shape) - volume(board_only) == pytest.approx(4 * 4 * 0.2 + 2 * 2, rel=0.01)
