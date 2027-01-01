"""What is read from a real board: folds, traces, pads, drills and components."""

import pytest

from geometry import extract_geometry
from kicad_parser import KiCadPCB
from markers import detect_fold_markers


@pytest.fixture(scope="module")
def h_shape():
    from pathlib import Path
    pcb = KiCadPCB.load(Path(__file__).parent / "test_data" / "h_shape.kicad_pcb")
    return extract_geometry(pcb), detect_fold_markers(pcb, layer="User.1"), pcb


def test_h_shape_detects_8_folds(h_shape):
    """H-shape PCB should have 8 fold markers."""
    board, markers, pcb = h_shape
    assert len(markers) == 8


def test_h_shape_has_traces(h_shape):
    """H-shape PCB should have traces on F.Cu and B.Cu."""
    board, markers, pcb = h_shape
    all_traces = []
    for layer, traces in board.traces.items():
        all_traces.extend(traces)
    assert len(all_traces) >= 5, f"Expected >= 5 traces, got {len(all_traces)}"


def test_h_shape_has_pads(h_shape):
    """H-shape PCB should have pads from footprints."""
    board, markers, pcb = h_shape
    assert len(board.all_pads) >= 10, f"Expected >= 10 pads, got {len(board.all_pads)}"


def test_oval_drill_parsing(h_shape):
    """Oval drills like (drill oval 0.8 1.7) should parse correctly."""
    board, markers, pcb = h_shape
    fps = pcb.get_footprints()
    # Audio jack has oval drills
    oval_pads = [
        p for fp in fps for p in fp.pads
        if p.pad_type == 'thru_hole' and p.shape == 'roundrect'
    ]
    assert len(oval_pads) > 0, "Should find through-hole roundrect pads"
    for pad in oval_pads:
        assert pad.drill > 0, (
            f"Oval drill should parse to > 0, got {pad.drill}"
        )


def test_oval_drill_max_dimension(h_shape):
    """Oval drill (drill oval 0.8 1.7) should use max dimension = 1.7."""
    board, markers, pcb = h_shape
    fps = pcb.get_footprints()
    oval_pads = [
        p for fp in fps for p in fp.pads
        if p.pad_type == 'thru_hole' and p.shape == 'roundrect'
    ]
    for pad in oval_pads:
        assert pad.drill == 1.7, (
            f"Expected max(0.8, 1.7) = 1.7, got {pad.drill}"
        )


def test_wildcard_cu_layer(h_shape):
    """Through-hole pads with *.Cu should resolve to F.Cu or B.Cu."""
    board, markers, pcb = h_shape
    # J1 Conn_01x02 is on F.Cu with *.Cu pads
    j1 = [c for c in board.components
          if c.reference == 'J1' and c.center == (5.0, 12.0)][0]
    for pad in j1.pads:
        assert pad.layer == 'F.Cu', (
            f"Through-hole pad on F.Cu footprint should be F.Cu, got {pad.layer}"
        )


def test_rotated_component_bbox_contains_pads(h_shape):
    """Bounding box for rotated components should include all pad positions."""
    board, markers, pcb = h_shape
    for comp in board.components:
        if comp.angle == 0:
            continue
        bb = comp.bounding_box
        for pad in comp.pads:
            cx, cy = pad.center
            assert bb.min_x - 0.2 <= cx <= bb.max_x + 0.2, (
                f"{comp.reference} pad ({cx:.2f},{cy:.2f}) x outside "
                f"bbox [{bb.min_x:.2f},{bb.max_x:.2f}]"
            )
            assert bb.min_y - 0.2 <= cy <= bb.max_y + 0.2, (
                f"{comp.reference} pad ({cx:.2f},{cy:.2f}) y outside "
                f"bbox [{bb.min_y:.2f},{bb.max_y:.2f}]"
            )
