"""
3D Viewer for flex PCB visualization.

Uses wxPython + OpenGL (wx.glcanvas) for rendering.
Requires PyOpenGL to be installed in KiCad's Python environment.
"""

import os
import threading
import traceback
from functools import partial

import wx

try:
    from .angle_row import GREEN, GREY, ORANGE, RED, AngleRow, text_width
    from .config import FlexConfig
    from .folding import Folding, split_board
    from .geometry import extract_geometry
    from .kicad_parser import KiCadPCB
    from .layers import (
        build_board_layer, build_components_layer, build_pads_layer, build_stiffeners_layer, build_traces_layer,
    )
    from .markers import (
        angle_from_names, angles_after_refresh, detect_fold_markers, named_angles, named_angles_after_refresh, names_in,
    )
    from .model_layer import ModelShapes, build_models_layer
    from .save_angles import SAME, angle_changes
    from .stiffener import extract_stiffeners
    from .swig_board import change_open_board, read_open_board, write_angles
    from .validation import validate_design, get_fold_radius_status
    from .viewer_export import ExportActions
    from .viewer_panel import MOUSE_HELP, ControlPanel
except ImportError:
    from angle_row import GREEN, GREY, ORANGE, RED, AngleRow, text_width
    from config import FlexConfig
    from folding import Folding, split_board
    from geometry import extract_geometry
    from kicad_parser import KiCadPCB
    from layers import (
        build_board_layer, build_components_layer, build_pads_layer, build_stiffeners_layer, build_traces_layer,
    )
    from markers import (
        angle_from_names, angles_after_refresh, detect_fold_markers, named_angles, named_angles_after_refresh, names_in,
    )
    from model_layer import ModelShapes, build_models_layer
    from save_angles import SAME, angle_changes
    from stiffener import extract_stiffeners
    from swig_board import change_open_board, read_open_board, write_angles
    from validation import validate_design, get_fold_radius_status
    from viewer_export import ExportActions
    from viewer_panel import MOUSE_HELP, ControlPanel

CHECK_DELAY = 200  # ms without angle changes before the design is checked again


def count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


class FlexViewerFrame(ControlPanel, ExportActions, wx.Frame):
    """Main viewer window."""

    def __init__(self, parent=None, board_geometry=None, fold_markers=None,
                 config: FlexConfig = None, pcb: KiCadPCB = None, pcb_filepath: str = None,
                 kicad_ipc=None, write_over_ipc=None):
        super().__init__(
            parent,
            title="Flex PCB Viewer",
            size=(1100, 750),
            style=wx.DEFAULT_FRAME_STYLE
        )

        self.board_geometry = board_geometry
        self.fold_markers = fold_markers or []
        self.fold_sliders = []  # one AngleRow for each fold
        self.named_rows = {}    # and one for each named angle
        self._board_angles = [m.angle_degrees for m in self.fold_markers]

        self.folding = None          # where the regions of the board are now
        self._build_number = 0       # results of older builds are ignored
        self._models_wanted = False  # the 3D models of this board are loaded, or being loaded
        self._model_shapes = ModelShapes()
        self._stiffeners = []
        self._camera_is_set = False
        self._check_timer = None

        # Config and PCB reference
        self.pcb = pcb
        self.pcb_filepath = pcb_filepath
        self.kicad_ipc = kicad_ipc  # IPC connection (None for SWIG mode)
        self._write_over_ipc = write_over_ipc  # and a function that writes a list of AngleChange

        # Load saved config or use provided/default
        if config:
            self.config = config
        elif pcb_filepath:
            # Try to load saved settings for this PCB
            self.config = FlexConfig.load_for_pcb(pcb_filepath)
        else:
            self.config = FlexConfig()

        # Always get flex thickness from PCB board settings (read-only)
        if self.pcb:
            board_info = self.pcb.get_board_info()
            if board_info.thickness > 0:
                self.config.flex_thickness = board_info.thickness

        # Get available user layers from PCB
        self.available_layers = []
        if self.pcb:
            self.available_layers = self.pcb.get_user_layers()
        if not self.available_layers:
            self.available_layers = ["User.1", "User.2", "User.3", "User.4"]

        self._board_names = self._read_names(self.fold_markers)  # values on the board
        self._names = dict(self._board_names)                    # and as tried out here

        self.init_ui()
        # Status bar for build progress feedback ("Loading 3D models 100/563", etc.)
        self.CreateStatusBar(2)
        self.SetStatusWidths([-1, self.GetTextExtent(MOUSE_HELP).width + self.FromDIP(30)])
        self.SetStatusText(MOUSE_HELP, 1)
        self.SetStatusText("Ready")
        self.Centre()

        # Defer initial mesh build until after the frame is shown,
        # so the GUI appears immediately and layers load progressively.
        wx.CallAfter(self.update_mesh)

    def _set_status(self, text: str) -> None:
        """Thread-safe status-bar update. Safe to call from any thread."""
        wx.CallAfter(self.SetStatusText, text)


    def visible_layers(self) -> dict:
        """Which layers the user wants to see."""
        show_models = self.cb_3d_models.GetValue()
        return {
            'board': True,
            'traces': self.cb_traces.GetValue(),
            'pads': self.cb_pads.GetValue(),
            'components': self.cb_components.GetValue() and not show_models,
            '3d_models': show_models,
            'stiffeners': self.cb_stiffeners.GetValue(),
        }

    def update_mesh(self):
        """Build all layers again, for a new board or new settings.

        The work runs in a thread, and each layer is shown as soon as it is
        ready. The 3D models follow at the end, and only when they are shown.
        Changing an angle does not need any of this: see on_fold_angle_changed.
        """
        if self.board_geometry is None:
            return
        for marker, slider in zip(self.fold_markers, self.fold_sliders):
            marker.angle_degrees = slider.get_angle()

        self._stiffeners = stiffeners = self._update_stiffener_status()
        board, markers = self.board_geometry, list(self.fold_markers)
        strips = max(1, self.config.bend_subdivisions)
        debug_regions = self.cb_debug_regions.GetValue()
        self._models_wanted = False

        def build(show):
            folding = Folding(split_board(board, markers))
            show('board', build_board_layer(board, folding, strips, debug_regions), folding)
            show('stiffeners', build_stiffeners_layer(board, folding, stiffeners, strips), folding)
            show('components', build_components_layer(board, folding), folding)
            show('pads', build_pads_layer(board, folding, strips), folding)
            show('traces', build_traces_layer(board, folding, strips), folding)

        self._build_number += 1
        self._set_status("Building geometry…")
        self._in_background(build, then=self._load_models_if_shown)
        self.run_validation(stiffeners)

    def _in_background(self, build, then=None):
        """Run build(show) in a thread. It calls show(name, layer, folding) for each layer.

        Results are dropped when a newer build has started.
        """
        number = self._build_number

        def on_main_thread(action, *args):
            def run():
                if self and number == self._build_number:  # the window may be closed by now
                    action(*args)
            wx.CallAfter(run)

        def work():
            try:
                build(lambda *layer: on_main_thread(self._show_layer, *layer))
            except Exception as e:
                traceback.print_exc()
                on_main_thread(self.SetStatusText, f"Build failed: {e}")
                return
            on_main_thread(then or self.SetStatusText, *([] if then else ["Ready"]))

        threading.Thread(target=work, daemon=True).start()

    def _show_layer(self, name, layer, folding):
        """Show a finished layer."""
        folding.update(self.cb_bend.GetValue())  # the layer may have brought new groups
        self.folding = folding
        self.canvas.set_layer(name, layer, folding, self.visible_layers()[name])
        if name == 'board' and not self._camera_is_set:
            self.canvas.center_camera()
            self._camera_is_set = True

    def _load_models_if_shown(self):
        """Load the 3D models, once per board, when the user wants to see them."""
        if self._models_wanted:
            return
        if not self.cb_3d_models.GetValue():
            self.SetStatusText("Ready")
            return
        self._models_wanted = True
        board, folding, pcb, path = self.board_geometry, self.folding, self.pcb, self.pcb_filepath

        def build(show):
            layer = build_models_layer(board, folding, os.path.dirname(path) if path else None, pcb, path,
                                       on_progress=self._set_status, shapes=self._model_shapes)
            show('3d_models', layer, folding)
        self._in_background(build)

    def _update_stiffener_status(self):
        """Return the board's stiffeners and describe them in the settings panel.

        Hidden stiffeners are returned too: they still matter for validation,
        and must be ready when the user shows them again.
        """
        stiffeners = []
        if not self.pcb:
            text, colour = "(No PCB loaded)", GREY
        elif not self.config.has_stiffener:
            text, colour = "(Set thickness > 0)", GREY
        else:
            stiffeners = extract_stiffeners(self.pcb, self.config)
            if not self.cb_stiffeners.GetValue():
                text, colour = "(Display disabled)", GREY
            elif stiffeners:
                counts = [(side, sum(1 for s in stiffeners if s.side == side))
                          for side in ("top", "bottom")]
                text = "Found: " + ", ".join(f"{n} {side}" for side, n in counts if n)
                colour = GREEN
            else:
                layers = [self.config.stiffener_layer_top, self.config.stiffener_layer_bottom]
                text = f"No shapes on {', '.join(l for l in layers if l)}"
                colour = ORANGE

        self.label_stiffener_status.SetLabel(text)
        self.label_stiffener_status.SetForegroundColour(colour)
        return stiffeners

    def on_fold_angle_changed(self, fold_index: int, angle: float):
        """Fold the board to a new angle. This is fast enough to follow the control."""
        if fold_index < len(self.fold_markers):
            self.fold_markers[fold_index].angle_degrees = angle
            self._mark_folds_that_differ()
        self._fold_board()

    def on_named_angle_changed(self, name: str, angle: float):
        """Change all folds that use a name."""
        self._names[name] = angle
        for marker, row in zip(self.fold_markers, self.fold_sliders):
            if name in names_in(marker.angle_label):
                value = angle_from_names(marker.angle_label, self._names)
                if value is not None:
                    marker.angle_degrees = value
                    row.set_angle(value)
        self._mark_folds_that_differ()
        self._fold_board()

    def _mark_folds_that_differ(self):
        for marker, row in zip(self.fold_markers, self.fold_sliders):
            value = angle_from_names(marker.angle_label, self._names)
            row.set_differs(value is not None and abs(value - marker.angle_degrees) > 1e-6)
        self.btn_save_angles.Enable(
            any(abs(m.angle_degrees - angle) > SAME for m, angle in zip(self.fold_markers, self._board_angles))
            or any(abs(angle - self._board_names.get(name, 0.0)) > SAME for name, angle in self._names.items()))

    def _fold_board(self):
        """Move the 3D view to the angles of the fold markers."""
        if self.folding is not None:
            self.folding.update(self.cb_bend.GetValue())
            self.canvas.fold()
        # The checks take longer than the folding, so they wait for a pause
        if self._check_timer is None:
            self._check_timer = wx.CallLater(CHECK_DELAY, self._check_after_angle_change)
        else:
            self._check_timer.Start(CHECK_DELAY)

    def _check_after_angle_change(self):
        if self:
            self.run_validation(self._stiffeners)

    def run_validation(self, stiffeners: list = None):
        """Run validation checks and update UI."""
        if not hasattr(self, 'validation_text'):
            return

        # Get stiffeners if not provided
        if stiffeners is None and self.pcb and self.config.has_stiffener:
            stiffeners = extract_stiffeners(self.pcb, self.config)

        stiffeners = stiffeners or []

        # Run validation
        result = validate_design(
            self.fold_markers,
            self.board_geometry,
            stiffeners,
            self.config
        )

        # Update fold slider status indicators
        for i, slider in enumerate(self.fold_sliders):
            if i < len(self.fold_markers):
                status = get_fold_radius_status(self.fold_markers[i], self.config)

                # Check if this fold has stiffener conflicts
                fold_errors = [w for w in result.get_by_category("stiffener")
                              if w.details.get("fold_index") == i]
                if fold_errors:
                    status = "red"
                    tooltip = fold_errors[0].message
                else:
                    # Get radius warning if any
                    radius_warnings = [w for w in result.get_by_category("bend_radius")
                                      if w.details.get("fold_index") == i]
                    if radius_warnings:
                        tooltip = radius_warnings[0].message
                    else:
                        tooltip = f"Radius: {self.fold_markers[i].radius:.2f}mm"

                slider.set_status(status, tooltip)

        # Update validation panel
        if result.has_errors or result.has_warnings:
            error_count = result.error_count
            warning_count = result.warning_count

            if error_count > 0:
                self.validation_text.SetLabel(f"{count(error_count, 'error')}, {count(warning_count, 'warning')}")
                self.validation_text.SetForegroundColour(RED)
            else:
                self.validation_text.SetLabel(count(warning_count, 'warning'))
                self.validation_text.SetForegroundColour(ORANGE)

            problems = sorted((w for w in result.warnings if w.severity != "info"), key=lambda w: w.severity)
            self.validation_details.ChangeValue("\n".join(f"{w.severity.capitalize()}: {w.message}" for w in problems))
            self.validation_details.Show()
        else:
            self.validation_text.SetLabel("No problems found")
            self.validation_text.SetForegroundColour(GREEN)
            self.validation_details.Hide()

        # Force layout update
        self.validation_text.GetParent().Layout()

    def on_wireframe_toggle(self, event):
        """Handle wireframe toggle."""
        self.canvas.set_wireframe(self.cb_wireframe.GetValue())

    def on_display_option_changed(self, event):
        """Show and hide layers. Only the 3D models may have to be loaded first."""
        for name, visible in self.visible_layers().items():
            self.canvas.set_layer_visible(name, visible)
        self._update_stiffener_status()
        if self.canvas.has_layer('traces'):  # otherwise the first build is still running
            self._load_models_if_shown()

    def on_settings_changed(self, event):
        """Handle PCB settings change."""
        # Update config from UI (flex_thickness is read-only from board settings)

        # Top stiffener layer (index 0 = "(none)")
        top_idx = self.choice_stiffener_layer_top.GetSelection()
        if top_idx > 0 and (top_idx - 1) < len(self.available_layers):
            self.config.stiffener_layer_top = self.available_layers[top_idx - 1]
        else:
            self.config.stiffener_layer_top = ""

        # Bottom stiffener layer (index 0 = "(none)")
        bottom_idx = self.choice_stiffener_layer_bottom.GetSelection()
        if bottom_idx > 0 and (bottom_idx - 1) < len(self.available_layers):
            self.config.stiffener_layer_bottom = self.available_layers[bottom_idx - 1]
        else:
            self.config.stiffener_layer_bottom = ""

        self.config.stiffener_thickness = self.spin_stiffener_thickness.GetValue()
        self.config.bend_subdivisions = self.spin_subdivisions.GetValue()

        # Marker layer
        marker_idx = self.choice_marker_layer.GetSelection()
        if marker_idx >= 0 and marker_idx < len(self.available_layers):
            self.config.marker_layer = self.available_layers[marker_idx]

        self._autosave_settings()

        # Refresh mesh with new settings
        self.update_mesh()

    def on_limits_changed(self, event):
        """Check the design again with other limits. The 3D view stays as it is."""
        self.config.min_bend_radius_factor = self.spin_min_radius.GetValue()
        self.config.check_components = self.cb_check_components.GetValue()
        self.label_min_radius.SetLabel(f"{self.config.min_bend_radius:.2f} mm")
        self._autosave_settings()
        self.run_validation(self._stiffeners)

    def on_marker_layer_changed(self, event):
        """Look for fold markers on the newly chosen layer."""
        marker_idx = self.choice_marker_layer.GetSelection()
        if 0 <= marker_idx < len(self.available_layers):
            self.config.marker_layer = self.available_layers[marker_idx]
        self._autosave_settings()

        if self.pcb:
            self._set_fold_markers(detect_fold_markers(self.pcb, layer=self.config.marker_layer))
            self.update_mesh()

    def _autosave_settings(self):
        """Save settings next to the board, if the board has a location."""
        if not self.pcb_filepath:
            return
        try:
            self.config.save_for_pcb(self.pcb_filepath)
        except OSError as e:
            self.SetStatusText(f"Settings not saved: {e}")

    def _set_fold_markers(self, markers, angles=None, names=None):
        """Replace the folds and their controls.

        Args:
            markers: Fold markers as read from the board
            angles: Angles to show instead of the board's, one per marker
            names: Named angles to show instead of the board's
        """
        self._board_angles = [m.angle_degrees for m in markers]
        self._board_names = self._read_names(markers)
        self._names = dict(names if names is not None else self._board_names)
        for marker, angle in zip(markers, angles or []):
            marker.angle_degrees = angle
        self.fold_markers = markers

        self.fold_panel.Freeze()
        self.fold_sizer.Clear(delete_windows=True)
        self._add_fold_controls()
        self.fold_panel.Layout()
        self.fold_panel.FitInside()
        self.fold_panel.Thaw()

    def _read_names(self, markers, pcb=None) -> dict:
        pcb = pcb or self.pcb
        return named_angles(pcb, markers, self.config.marker_layer) if pcb else {}

    def _add_fold_controls(self):
        """Create a control for each named angle and each fold, or a hint when there are none."""
        self.fold_sliders, self.named_rows = [], {}
        panel, sizer, markers = self.fold_panel, self.fold_sizer, self.fold_markers
        border = self.FromDIP(10)
        if not markers:
            self._add_heading(panel, sizer, "No folds found",
                              f"Draw folds on the {self.config.marker_layer} layer with\n"
                              "Create Fold, then click Refresh.")
            self.btn_save_angles.Disable()
            return

        def add(row):
            sizer.Add(row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, border)
            sizer.AddSpacer(border // 2)
            return row

        if self._names:
            self._add_heading(panel, sizer, "Named angles", "Change all folds that share a name.")
            users = {name: [i for i, m in enumerate(markers) if name in names_in(m.angle_label)] for name in self._names}
            counts = {name: count(len(folds), 'fold') for name, folds in users.items()}
            # Bold text is a little wider than what is measured here
            width, note_width = int(text_width(panel, self._names) * 1.2), text_width(panel, counts.values())
            for name, angle in self._names.items():
                row = add(AngleRow(panel, name, angle, partial(self.on_named_angle_changed, name),
                                   note=counts[name], title_width=width, note_width=note_width, bold=True))
                row.note_text.SetToolTip("Used by fold " + ", ".join(str(i + 1) for i in users[name]))
                self.named_rows[name] = row

        self._add_heading(panel, sizer, "Folds")
        titles = [f"Fold {i + 1}" for i in range(len(markers))]
        width = text_width(panel, titles)
        note_width = text_width(panel, [f"≠ {m.angle_label}" for m in markers if m.angle_label])
        for i, marker in enumerate(markers):
            self.fold_sliders.append(add(AngleRow(
                panel, titles[i], marker.angle_degrees, partial(self.on_fold_angle_changed, i),
                note=marker.angle_label, title_width=width, note_width=note_width)))
        sizer.AddSpacer(border)
        self._mark_folds_that_differ()

    def on_save_settings(self, event):
        """Save settings to file."""
        if self.pcb_filepath:
            try:
                self.config.save_for_pcb(self.pcb_filepath)
                wx.MessageBox(
                    f"Settings saved for:\n{self.pcb_filepath}",
                    "Settings Saved",
                    wx.OK | wx.ICON_INFORMATION
                )
            except Exception as e:
                wx.MessageBox(
                    f"Error saving settings:\n{e}",
                    "Save Error",
                    wx.OK | wx.ICON_ERROR
                )
        else:
            # No PCB file, save to a chosen location
            with wx.FileDialog(
                self,
                "Save Settings",
                wildcard="JSON files (*.json)|*.json",
                style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT
            ) as dialog:
                if dialog.ShowModal() == wx.ID_OK:
                    try:
                        self.config.save(dialog.GetPath())
                        wx.MessageBox(
                            f"Settings saved to:\n{dialog.GetPath()}",
                            "Settings Saved",
                            wx.OK | wx.ICON_INFORMATION
                        )
                    except Exception as e:
                        wx.MessageBox(
                            f"Error saving settings:\n{e}",
                            "Save Error",
                            wx.OK | wx.ICON_ERROR
                        )

    def on_refresh(self, event):
        """Read the board again and redraw it."""
        if not self.pcb_filepath and not self.kicad_ipc:
            self.update_mesh()
            return
        try:
            self.pcb = self._read_current_board()
            self.board_geometry = extract_geometry(self.pcb)
            markers = detect_fold_markers(self.pcb, layer=self.config.marker_layer)
            angles = angles_after_refresh(
                self._board_angles,
                [s.get_angle() for s in self.fold_sliders],
                [m.angle_degrees for m in markers])
            names = named_angles_after_refresh(self._board_names, self._names, self._read_names(markers))
            if len(markers) != len(self._board_angles):
                names = None  # all folds get the board's angles, so the names must too
            else:
                # A fold edited on the board follows its name, which may have another value here
                angles = [self._angle_now(m, angle, names) for m, angle in zip(markers, angles)]
            self._set_fold_markers(markers, angles, names)
            self.update_mesh()
        except Exception as e:
            wx.MessageBox(f"Error refreshing the board:\n{e}", "Refresh Error",
                          wx.OK | wx.ICON_ERROR)

    def on_save_angles(self, event):
        """Write the angles shown here to the fold markers of the board."""
        try:
            pcb = self._read_current_board()
            markers = detect_fold_markers(pcb, layer=self.config.marker_layer)
            if ([(m.item_id, m.angle_label, m.angle_degrees) for m in markers]
                    != [(m.item_id, m.angle_label, angle) for m, angle in zip(self.fold_markers, self._board_angles)]
                    or self._read_names(markers, pcb) != self._board_names):
                self.on_refresh(None)
                wx.MessageBox("The folds were changed in KiCad, and have been read again.\n\n"
                              "Check the angles, then save them again.", "Save Angles", wx.OK | wx.ICON_INFORMATION)
                return
            changes = angle_changes(pcb, markers, [m.angle_degrees for m in self.fold_markers],
                                    self._names, self.config.marker_layer)
            if not changes:
                return
            lines = list(dict.fromkeys(change.description for change in changes))
            if len(lines) > 15:
                lines[15:] = [f"... and {len(lines) - 15} more"]
            if wx.MessageBox("Write these angles to the board?\n\n" + "\n".join(lines)
                             + "\n\nSave the board in KiCad afterwards to keep them in its file.",
                             "Save Angles", wx.YES_NO | wx.ICON_QUESTION) != wx.YES:
                return
            self._write_angles(changes)
        except Exception as e:
            wx.MessageBox(f"The angles could not be saved:\n{e}", "Save Angles", wx.OK | wx.ICON_ERROR)
            return
        self.on_refresh(None)

    def _write_angles(self, changes):
        """Change the fold markers of the board that is open in KiCad."""
        if self._write_over_ipc is not None:
            self._write_over_ipc(changes)
            return
        try:
            import pcbnew
        except ImportError:
            pcbnew = None
        board = pcbnew.GetBoard() if pcbnew else None
        if board is None:
            raise ValueError("The board is not open in KiCad.")
        change_open_board(lambda: write_angles(pcbnew, board, changes))
        pcbnew.Refresh()

    @staticmethod
    def _angle_now(marker, angle, names):
        value = angle_from_names(marker.angle_label, names)
        return value if value is not None and angle == marker.angle_degrees else angle

    def _read_current_board(self):
        """Board as it is in KiCad now, including unsaved edits when possible."""
        if self.kicad_ipc is not None:
            return KiCadPCB.parse(self.kicad_ipc.get_board().get_as_string())
        try:
            import pcbnew
        except ImportError:  # running outside KiCad
            return KiCadPCB.load(self.pcb_filepath)
        return read_open_board(pcbnew, self.pcb_filepath)

    def on_reset_view(self, event):
        """Reset camera to default view."""
        self.canvas.camera_rot_x = 30.0
        self.canvas.camera_rot_z = 45.0
        self.canvas.center_camera()
