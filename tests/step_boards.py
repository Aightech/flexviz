"""Small boards for the STEP tests."""

import math

from geometry import extract_geometry
from kicad_parser import KiCadPCB
from markers import FoldMarker
from step_export import board_to_step_native
from step_file import StepFile

THICKNESS = 0.2


def board(*shapes, width=40, height=20, footprints=""):
    """A rectangular board with its corner at (100, 50), and more Edge.Cuts shapes."""
    x, y = 100, 50
    text = f'''(kicad_pcb (version 20240108) (generator "test") (general (thickness {THICKNESS}))
      (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user) (49 "User.2" user))
      (gr_rect (start {x} {y}) (end {x + width} {y + height}) (layer "Edge.Cuts"))
      {" ".join(shapes)} {footprints})'''
    return KiCadPCB.parse(text)


def circle(x, y, radius, layer="Edge.Cuts"):
    return f'(gr_circle (center {x} {y}) (end {x + radius} {y}) (layer "{layer}"))'


def slot(x, y, length, radius):
    """A slot with round ends, drawn as lines and arcs."""
    a, b, r = x - length / 2, x + length / 2, radius
    return f'''(gr_line (start {a} {y - r}) (end {b} {y - r}) (layer "Edge.Cuts"))
      (gr_arc (start {b} {y - r}) (mid {b + r} {y}) (end {b} {y + r}) (layer "Edge.Cuts"))
      (gr_line (start {b} {y + r}) (end {a} {y + r}) (layer "Edge.Cuts"))
      (gr_arc (start {a} {y + r}) (mid {a - r} {y}) (end {a} {y - r}) (layer "Edge.Cuts"))'''


def fold(x, angle=90.0, width=4.0, y1=50, y2=70):
    """A fold across the board, around a vertical line at x."""
    a, b = x - width / 2, x + width / 2
    return FoldMarker((a, y1), (a, y2), (b, y1), (b, y2), angle, width, (0.0, 1.0), (x, (y1 + y2) / 2))


def export(tmp_path, pcb, folds=(), **options):
    path = tmp_path / "board.step"
    assert board_to_step_native(extract_geometry(pcb), list(folds), str(path), pcb=pcb, **options)
    step = StepFile(path)
    assert not step.missing_references()
    assert not step.open_edges()
    return step


def bent_volume(area, angle, width=4.0):
    """Volume of a piece of board in a bend. The outside is stretched, the inside is not."""
    return area * THICKNESS * (1 + THICKNESS / 2 * math.radians(angle) / width)
