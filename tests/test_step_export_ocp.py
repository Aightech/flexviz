"""The build123d/OCP backend must write closed solids, not open shells."""

import pytest

pytest.importorskip("build123d")

from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer

from geometry import extract_geometry
from kicad_parser import KiCadPCB
from markers import detect_fold_markers
from step_export import board_to_step_native
from step_export_ocp import board_to_step_ocp


def count(shape, kind):
    explorer, n = TopExp_Explorer(shape, kind), 0
    while explorer.More():
        n += 1
        explorer.Next()
    return n


def export(path, out, exporter):
    pcb = KiCadPCB.load(path)
    assert exporter(extract_geometry(pcb), detect_fold_markers(pcb), str(out), pcb=pcb)
    reader = STEPControl_Reader()
    reader.ReadFile(str(out))
    reader.TransferRoots()
    return reader.OneShape()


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
