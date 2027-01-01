#!/usr/bin/env python3
"""
IPC API entrypoint: Create Fold Marker

Launched by KiCad as a separate process via the IPC plugin system.
Reads the current selection, shows a parameter dialog, creates fold
marker geometry, and optionally lets the user position it interactively.
"""

import sys
import os
import math

# Add plugin directory to path for local imports
PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)

from ipc_common import board_file_path, load_config, require

require("kipy", "wx")

import wx
from kipy import KiCad
from kipy.board_types import BoardLayer, BoardSegment, LeaderDimension, Pad, Via
from kipy.geometry import Vector2
from kipy.proto.common.types.enums_pb2 import StrokeLineStyle
from kipy.util.units import from_mm, to_mm

from fold_dialog import FoldParametersDialog
from fold_math import compute_fold_marker_geometry, layer_not_enabled_message


# ---- Selection helpers -------------------------------------------------------

def get_selected_line_ipc(board):
    """Get a selected line segment from the board via IPC. Returns ((x,y), (x,y)) in mm or None."""
    selection = board.get_selection()

    for item in selection:
        if isinstance(item, BoardSegment):
            return (
                (to_mm(item.start.x), to_mm(item.start.y)),
                (to_mm(item.end.x), to_mm(item.end.y)),
            )

    return None


def get_selected_points_ipc(board):
    """Get two selected points (pads, vias, etc.) via IPC. Returns ((x,y), (x,y)) in mm or None."""
    selection = board.get_selection()
    points = []

    for item in selection:
        if isinstance(item, Pad):
            pos = item.position
            points.append((to_mm(pos.x), to_mm(pos.y)))
        elif isinstance(item, Via):
            pos = item.position
            points.append((to_mm(pos.x), to_mm(pos.y)))
        elif isinstance(item, BoardSegment):
            # Use midpoint of segment as a point
            mx = (to_mm(item.start.x) + to_mm(item.end.x)) / 2
            my = (to_mm(item.start.y) + to_mm(item.end.y)) / 2
            points.append((mx, my))

    if len(points) >= 2:
        return points[0], points[1]
    return None


# ---- Marker creation ---------------------------------------------------------

def marker_layer(board, config):
    """KiCad layer that holds the fold markers, e.g. "User.3" -> BL_User_3.

    Raises:
        ValueError: If the board does not use that layer
    """
    layer = getattr(BoardLayer, "BL_" + config.marker_layer.replace(".", "_"), BoardLayer.BL_User_1)
    if layer not in board.get_enabled_layers():
        raise ValueError(layer_not_enabled_message(config.marker_layer))
    return layer


def create_marker(board, geom, layer):
    """Add two dotted lines and an angle leader as one undo step; return the items."""
    def vector(point):
        return Vector2.from_xy(from_mm(point[0]), from_mm(point[1]))

    def dotted_line(start, end):
        line = BoardSegment()
        line.start, line.end, line.layer = vector(start), vector(end), layer
        line.attributes.stroke.width = from_mm(0.15)
        line.attributes.stroke.style = StrokeLineStyle.SLS_DOT
        return line

    leader = LeaderDimension()
    leader.start, leader.end, leader.layer = vector(geom.dim_start), vector(geom.dim_end), layer
    leader.override_text_enabled = True
    leader.override_text = geom.angle_text
    # The API applies no defaults: unset sizes are zero and the text lands at the sheet origin
    leader.line_thickness = from_mm(0.15)
    leader.arrow_length = from_mm(1.27)
    leader.text.position = vector(geom.dim_end)
    leader.text.attributes.size = Vector2.from_xy(from_mm(1.5), from_mm(1.5))
    leader.text.attributes.stroke_width = from_mm(0.2)

    commit = board.begin_commit()
    try:
        created = board.create_items([dotted_line(geom.line1_start, geom.line1_end),
                                      dotted_line(geom.line2_start, geom.line2_end), leader])
        board.push_commit(commit, "Create fold marker")
    except Exception:
        board.drop_commit(commit)
        raise
    return created


# ---- Main -------------------------------------------------------------------

def main():
    kicad = KiCad()
    board = kicad.get_board()

    # Read selection
    line_points = get_selected_line_ipc(board)
    if line_points is None:
        line_points = get_selected_points_ipc(board)

    if line_points is None:
        app = wx.App()
        wx.MessageBox(
            "Please select a line or two points first.\n\n"
            "How to use:\n"
            "1. Draw a line where you want the fold\n"
            "2. Select the line\n"
            "3. Run this tool\n\n"
            "Or select two pads/vias to define endpoints.",
            "Create Fold - Select First",
            wx.OK | wx.ICON_INFORMATION,
        )
        return

    point_a_mm, point_b_mm = line_points

    dx = point_b_mm[0] - point_a_mm[0]
    dy = point_b_mm[1] - point_a_mm[1]
    length_mm = math.sqrt(dx * dx + dy * dy)

    if length_mm < 0.1:
        app = wx.App()
        wx.MessageBox("Selected line is too short.", "Create Fold", wx.OK | wx.ICON_WARNING)
        return

    app = wx.App()
    try:
        layer = marker_layer(board, load_config(board_file_path(board)))
    except ValueError as error:
        wx.MessageBox(str(error), "Create Fold", wx.OK | wx.ICON_WARNING)
        return

    dlg = FoldParametersDialog(None, length_mm)
    if dlg.ShowModal() != wx.ID_OK:
        dlg.Destroy()
        return
    angle_degrees, radius_mm = dlg.get_result()
    dlg.Destroy()

    # Compute fold marker geometry in mm
    geom = compute_fold_marker_geometry(point_a_mm, point_b_mm, angle_degrees, radius_mm)
    if geom is None:
        wx.MessageBox("Failed to compute fold geometry.", "Create Fold", wx.OK | wx.ICON_ERROR)
        return

    created = create_marker(board, geom, layer)

    # Let user position the marker interactively
    if created:
        try:
            board.interactive_move([item.id for item in created])
        except Exception:
            pass  # interactive_move may not be supported in all versions


if __name__ == "__main__":
    main()
