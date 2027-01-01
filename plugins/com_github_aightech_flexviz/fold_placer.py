"""
Fold Placer - Interactive fold marker creation for KiCad.

Workflow:
1. Select a line on the board (this will be the fold centerline)
2. Run the "Create Fold" tool
3. Enter angle and radius in the simple dialog
4. Done!

Alternative: Select two points/pads to define the fold line endpoints.
"""

import math
import pcbnew
import wx

try:
    from .config import FlexConfig
    from .fold_dialog import FoldParametersDialog
    from .fold_math import compute_fold_marker_geometry, format_angle, layer_not_enabled_message
except ImportError:
    from config import FlexConfig
    from fold_dialog import FoldParametersDialog
    from fold_math import compute_fold_marker_geometry, format_angle, layer_not_enabled_message


# KiCad internal units are nanometers
# 1 mm = 1,000,000 nm
IU_PER_MM = 1000000


def mm_to_iu(mm):
    """Convert millimeters to KiCad internal units."""
    return int(mm * IU_PER_MM)


def iu_to_mm(iu):
    """Convert KiCad internal units to millimeters."""
    return iu / IU_PER_MM


class FoldMarkerCreator:
    """Creates fold marker geometry on the PCB."""

    LINE_WIDTH_MM = 0.15

    def __init__(self, board):
        self.board = board
        # Draw where the viewer looks for folds, e.g. "User.3" -> pcbnew.User_3
        path = board.GetFileName()
        config = FlexConfig.load_for_pcb(path) if path else FlexConfig()
        self.marker_layer = getattr(pcbnew, config.marker_layer.replace(".", "_"), pcbnew.User_1)
        if not board.IsLayerEnabled(self.marker_layer):
            raise ValueError(layer_not_enabled_message(config.marker_layer))

    def create_fold_marker(self, point_a, point_b, angle_degrees, radius_mm):
        """Create a fold marker with two parallel lines and a dimension."""
        created_items = []

        # Compute geometry in KiCad internal units (points are already in IU)
        radius_iu = mm_to_iu(radius_mm)
        geom = compute_fold_marker_geometry(point_a, point_b, angle_degrees, radius_iu)
        if geom is None:
            return created_items

        # Create two parallel dotted lines
        line1 = self._create_line(geom.line1_start, geom.line1_end)
        created_items.append(line1)

        line2 = self._create_line(geom.line2_start, geom.line2_end)
        created_items.append(line2)

        # Create dimension annotation
        offset = geom.zone_width / 2  # already in KiCad units
        dim = self._create_dimension(point_a, point_b, angle_degrees, offset)
        if dim:
            created_items.append(dim)

        for item in created_items:
            self.board.Add(item)

        return created_items

    def _create_line(self, start, end):
        """Create a dotted line on the marker layer."""
        line = pcbnew.PCB_SHAPE(self.board)
        line.SetShape(pcbnew.SHAPE_T_SEGMENT)
        line.SetStart(pcbnew.VECTOR2I(int(start[0]), int(start[1])))
        line.SetEnd(pcbnew.VECTOR2I(int(end[0]), int(end[1])))
        line.SetLayer(self.marker_layer)
        line.SetWidth(mm_to_iu(self.LINE_WIDTH_MM))

        try:
            stroke = line.GetStroke()
            stroke.SetLineStyle(pcbnew.LINE_STYLE_DASH)
            line.SetStroke(stroke)
        except AttributeError:
            pass

        return line

    def _create_dimension(self, point_a, point_b, angle_degrees, offset):
        """Create a leader dimension annotation showing the fold angle."""
        try:
            mid_x = (point_a[0] + point_b[0]) / 2
            mid_y = (point_a[1] + point_b[1]) / 2

            dx = point_b[0] - point_a[0]
            dy = point_b[1] - point_a[1]
            length = math.sqrt(dx * dx + dy * dy)

            if length < 1:
                return None
        
            text_pos_x = int(mid_x + dx)
            text_pos_y = int(mid_y + dy)

            # Use leader dimension (arrow with text)
            dim = pcbnew.PCB_DIM_LEADER(self.board)
            dim.SetStart(pcbnew.VECTOR2I(int(mid_x), int(mid_y)))
            dim.SetEnd(pcbnew.VECTOR2I(text_pos_x, text_pos_y))
            dim.SetLayer(self.marker_layer)

            dim.SetOverrideTextEnabled(True)
            dim.SetOverrideText(format_angle(angle_degrees))

            # Explicitly set the text position
            dim.SetTextPos(pcbnew.VECTOR2I(text_pos_x, text_pos_y))

            dim.Update()
            return dim

        except Exception:
            return self._create_angle_text(point_a, point_b, angle_degrees, offset)

    def _create_angle_text(self, point_a, point_b, angle_degrees, offset):
        """Create a text annotation as fallback."""
        try:
            mid_x = (point_a[0] + point_b[0]) / 2
            mid_y = (point_a[1] + point_b[1]) / 2

            dx = point_b[0] - point_a[0]
            dy = point_b[1] - point_a[1]
            length = math.sqrt(dx * dx + dy * dy)

            if length < 1:
                return None

            perp_x = -dy / length
            perp_y = dx / length
            text_offset = offset + mm_to_iu(1.5)

            text = pcbnew.PCB_TEXT(self.board)
            text.SetText(format_angle(angle_degrees))
            text.SetPosition(pcbnew.VECTOR2I(
                int(mid_x + perp_x * text_offset),
                int(mid_y + perp_y * text_offset)
            ))
            text.SetLayer(self.marker_layer)
            text.SetTextSize(pcbnew.VECTOR2I(mm_to_iu(1.5), mm_to_iu(1.5)))

            angle_rad = math.atan2(dy, dx)
            text.SetTextAngle(pcbnew.EDA_ANGLE(math.degrees(angle_rad), pcbnew.DEGREES_T))

            return text

        except Exception:
            return None


def get_selected_line(board):
    """Get a selected line from the board. Returns (point_a, point_b) or None."""

    # Check board drawings
    for item in board.GetDrawings():
        if item.IsSelected():
            if hasattr(item, 'GetStart') and hasattr(item, 'GetEnd'):
                start = item.GetStart()
                end = item.GetEnd()
                return (start.x, start.y), (end.x, end.y)

    # Check footprint graphics
    for fp in board.GetFootprints():
        for item in fp.GraphicalItems():
            if item.IsSelected():
                if hasattr(item, 'GetStart') and hasattr(item, 'GetEnd'):
                    start = item.GetStart()
                    end = item.GetEnd()
                    return (start.x, start.y), (end.x, end.y)

    return None


def get_selected_points(board):
    """Get two selected points (pads, vias, or item positions). Returns (point_a, point_b) or None."""
    points = []

    # Check pads
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            if pad.IsSelected():
                pos = pad.GetPosition()
                points.append((pos.x, pos.y))

    # Check vias
    for track in board.GetTracks():
        if track.IsSelected() and track.GetClass() == "PCB_VIA":
            pos = track.GetPosition()
            points.append((pos.x, pos.y))

    # Check selected drawings (use center/position)
    for item in board.GetDrawings():
        if item.IsSelected():
            if hasattr(item, 'GetPosition'):
                pos = item.GetPosition()
                points.append((pos.x, pos.y))
            elif hasattr(item, 'GetCenter'):
                pos = item.GetCenter()
                points.append((pos.x, pos.y))

    if len(points) >= 2:
        return points[0], points[1]

    return None


def run_fold_placer():
    """Run the fold placer tool."""
    board = pcbnew.GetBoard()
    if board is None:
        wx.MessageBox("No board is open.", "Create Fold", wx.OK | wx.ICON_WARNING)
        return

    # Try to get line from selection
    line_points = get_selected_line(board)

    if line_points is None:
        # Try to get two points
        line_points = get_selected_points(board)

    if line_points is None:
        wx.MessageBox(
            "Please select a line or two points first.\n\n"
            "How to use:\n"
            "1. Draw a line where you want the fold\n"
            "2. Select the line\n"
            "3. Run this tool\n\n"
            "Or select two pads/vias to define endpoints.",
            "Create Fold - Select First",
            wx.OK | wx.ICON_INFORMATION
        )
        return

    point_a, point_b = line_points

    try:
        creator = FoldMarkerCreator(board)
    except ValueError as error:
        wx.MessageBox(str(error), "Create Fold", wx.OK | wx.ICON_WARNING)
        return

    # Calculate line length
    dx = point_b[0] - point_a[0]
    dy = point_b[1] - point_a[1]
    length_mm = iu_to_mm(math.sqrt(dx * dx + dy * dy))

    if length_mm < 0.1:
        wx.MessageBox(
            "Selected line is too short.\n"
            "Please select a longer line.",
            "Create Fold",
            wx.OK | wx.ICON_WARNING
        )
        return

    # Get main window
    frame = None
    for w in wx.GetTopLevelWindows():
        if 'PCB' in w.GetTitle() or 'Pcbnew' in w.GetTitle():
            frame = w
            break

    # Show simple parameters dialog
    dlg = FoldParametersDialog(frame, length_mm)

    if dlg.ShowModal() == wx.ID_OK:
        angle, radius = dlg.get_result()

        items = creator.create_fold_marker(point_a, point_b, angle, radius)

        if items:
            pcbnew.Refresh()
        else:
            wx.MessageBox(
                "Failed to create fold marker.",
                "Create Fold",
                wx.OK | wx.ICON_ERROR
            )

    dlg.Destroy()
