"""
3D Viewer for flex PCB visualization.

Uses wxPython + OpenGL (wx.glcanvas) for rendering.
Requires PyOpenGL to be installed in KiCad's Python environment.
"""

import os
import math
import threading

import wx

try:
    from .gl_canvas import OPENGL_AVAILABLE, check_opengl_available
except ImportError:
    from gl_canvas import OPENGL_AVAILABLE, check_opengl_available

try:
    from .mesh import (
        Mesh, compute_regions, build_board_layer, build_traces_layer, build_pads_layer,
        build_components_layer, build_3d_models_layer, build_stiffeners_layer,
        precompute_all_layers, retransform_all_layers,
    )
    from .bend_transform import create_fold_definitions
    from .geometry import BoardGeometry, extract_geometry
    from .markers import angles_after_refresh, detect_fold_markers
    from .config import FlexConfig
    from .kicad_parser import KiCadPCB
    from .stiffener import extract_stiffeners
    from .swig_board import read_open_board
    from .validation import validate_design, get_fold_radius_status
except ImportError:
    from mesh import (
        Mesh, compute_regions, build_board_layer, build_traces_layer, build_pads_layer,
        build_components_layer, build_3d_models_layer, build_stiffeners_layer,
        precompute_all_layers, retransform_all_layers,
    )
    from bend_transform import create_fold_definitions
    from geometry import BoardGeometry, extract_geometry
    from markers import angles_after_refresh, detect_fold_markers
    from config import FlexConfig
    from kicad_parser import KiCadPCB
    from stiffener import extract_stiffeners
    from swig_board import read_open_board
    from validation import validate_design, get_fold_radius_status

try:
    from .viewer_panel import FoldSlider, ControlPanel
    from .viewer_export import ExportActions
except ImportError:
    from viewer_panel import FoldSlider, ControlPanel
    from viewer_export import ExportActions


class FlexViewerFrame(ControlPanel, ExportActions, wx.Frame):
    """Main viewer window."""

    def __init__(self, parent=None, board_geometry=None, fold_markers=None,
                 config: FlexConfig = None, pcb: KiCadPCB = None, pcb_filepath: str = None,
                 kicad_ipc=None):
        super().__init__(
            parent,
            title="Flex PCB Viewer",
            size=(1100, 750),
            style=wx.DEFAULT_FRAME_STYLE
        )

        self.board_geometry = board_geometry
        self.fold_markers = fold_markers or []
        self.folds = create_fold_definitions(self.fold_markers)
        self.fold_sliders = []
        self._board_angles = [m.angle_degrees for m in self.fold_markers]

        # Precomputed mesh data for fast angle-only updates
        self._precomputed = None

        # Config and PCB reference
        self.pcb = pcb
        self.pcb_filepath = pcb_filepath
        self.kicad_ipc = kicad_ipc  # IPC connection (None for SWIG mode)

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

        # Track which layers have valid built meshes (used to decide whether a
        # checkbox toggle can do a fast visibility-flip or needs to rebuild
        # that one layer). Topology-changing operations (update_mesh) clear
        # this set; deliver() adds to it as builds finish.
        self._layers_built = set()
        # Cache of regions used by the most recent build, so focused
        # single-layer rebuilds (e.g. toggling Show 3D Models) can reuse them.
        self._cached_regions = None
        self._cached_active_regions = None
        self._cached_stiffeners = None

        self.init_ui()
        # Status bar for build progress feedback ("Loading 3D models 100/563", etc.)
        self.CreateStatusBar()
        self.SetStatusText("Ready")
        self.Centre()

        # Defer initial mesh build until after the frame is shown,
        # so the GUI appears immediately and layers load progressively.
        wx.CallAfter(self.update_mesh)

    def _set_status(self, text: str) -> None:
        """Thread-safe status-bar update. Safe to call from any thread."""
        wx.CallAfter(self.SetStatusText, text)


    def update_mesh(self):
        """Regenerate all layer meshes with current fold angles.

        All heavy work runs in a single background thread.  The thread
        computes regions, then builds each layer and delivers it to the
        canvas via wx.CallAfter so the GUI never blocks.

        Also precomputes angle-independent data so that subsequent
        on_fold_angle_changed calls can use the fast retransform path.
        """
        if self.board_geometry is None:
            return

        # Invalidate precomputed cache — full rebuild means topology may have changed
        self._precomputed = None

        # Update fold definitions and markers with current slider values
        for i, slider in enumerate(self.fold_sliders):
            angle_deg = slider.get_angle()
            if i < len(self.folds):
                self.folds[i].angle = math.radians(angle_deg)
            if i < len(self.fold_markers):
                self.fold_markers[i].angle_degrees = angle_deg

        # Extract stiffeners (updates UI label — must be on main thread)
        stiffeners = self._update_stiffener_status()

        # Snapshot all values the background thread needs
        bend_enabled = self.cb_bend.GetValue() if hasattr(self, 'cb_bend') else True
        pcb_dir = os.path.dirname(self.pcb_filepath) if self.pcb_filepath else None
        num_subs = self.config.bend_subdivisions if hasattr(self, 'config') else 1
        debug_reg = self.cb_debug_regions.GetValue() if hasattr(self, 'cb_debug_regions') else False
        board = self.board_geometry
        markers = list(self.fold_markers)
        pcb = self.pcb

        show_3d = self.cb_3d_models.GetValue() if hasattr(self, 'cb_3d_models') else False
        show_comp = self.cb_components.GetValue() if hasattr(self, 'cb_components') else False
        visibility = {
            'board': True,
            'traces': self.cb_traces.GetValue() if hasattr(self, 'cb_traces') else False,
            'pads': self.cb_pads.GetValue() if hasattr(self, 'cb_pads') else False,
            'components': show_comp and not show_3d,
            '3d_models': show_3d,
            'stiffeners': self.cb_stiffeners.GetValue() if hasattr(self, 'cb_stiffeners') else True,
        }

        # Bump generation counter so stale results are discarded
        if not hasattr(self, '_mesh_generation'):
            self._mesh_generation = 0
        self._mesh_generation += 1
        generation = self._mesh_generation

        # A full rebuild invalidates "what's been built". Hide layers that
        # should not be visible in this pass (cheap visibility-flip; the
        # old mesh stays in place so it doesn't blink, and the new mesh
        # will replace it as soon as the bg thread is done with it).
        self._layers_built = set()
        for layer_name, visible in visibility.items():
            self.canvas.set_layer_visible(layer_name, visible)

        viewer_self = self  # capture for background thread
        progress = lambda text: viewer_self._set_status(text)

        self._set_status("Building geometry…")

        def deliver(layer_name, mesh):
            """Post a layer to the canvas (called via wx.CallAfter)."""
            if generation != viewer_self._mesh_generation:
                return  # superseded by a newer rebuild
            viewer_self.canvas.set_single_layer(layer_name, mesh, visibility.get(layer_name, False))
            if mesh and getattr(mesh, 'vertices', None):
                viewer_self._layers_built.add(layer_name)

        def background_build():
            """Build all layers sequentially in a background thread.

            Hidden layers are skipped entirely — neither built nor delivered —
            so the existing canvas content for them stays in place (no blink)
            and on_display_option_changed can spawn a focused rebuild later
            when the user actually wants them. self._layers_built tracks which
            layers actually have current data.
            """
            try:
                regions, active_regions = compute_regions(
                    board, markers, num_subs, bend_enabled
                )
                # Cache regions for focused single-layer rebuilds.
                viewer_self._cached_regions = regions
                viewer_self._cached_active_regions = active_regions
                viewer_self._cached_stiffeners = stiffeners

                # Board first — it auto-centers the camera
                mesh = build_board_layer(board, markers, 1.0, num_subs, debug_reg, bend_enabled)
                wx.CallAfter(deliver, 'board', mesh)

                # Order: cheap-and-on-by-default first so they paint quickly,
                # then expensive opt-in layers. Each entry: (name, builder).
                builders = [
                    ('stiffeners', lambda p=None: build_stiffeners_layer(board, regions, stiffeners, bend_enabled)),
                    ('components', lambda p=None: build_components_layer(board, active_regions)),
                    ('pads', lambda p=None: build_pads_layer(board, active_regions)),
                    ('traces', lambda p=None: build_traces_layer(board, active_regions, markers, num_subs)),
                    ('3d_models', lambda p=progress: build_3d_models_layer(board, active_regions, pcb_dir, pcb, on_progress=p)),
                ]
                for name, fn in builders:
                    if generation != viewer_self._mesh_generation:
                        return  # new rebuild started, abandon this one
                    if not visibility.get(name, False):
                        # Layer is hidden — skip the build entirely. Leave any
                        # existing canvas content for this layer alone (the
                        # canvas visibility flag is already off). When the
                        # user later turns this layer on, on_display_option_changed
                        # decides whether to flip visibility or spawn a focused
                        # rebuild based on _layers_built.
                        continue
                    progress(f"Building {name}…")
                    try:
                        layer_mesh = fn()
                    except Exception as e:
                        print(f"Warning: failed to build {name}: {e}")
                        layer_mesh = Mesh()
                    wx.CallAfter(deliver, name, layer_mesh)

                # Precompute angle-independent data for fast retransform on
                # subsequent slider changes.  Only cache if bending is enabled
                # and this generation is still current.
                if bend_enabled and generation == viewer_self._mesh_generation:
                    try:
                        precomputed = precompute_all_layers(
                            board, markers, num_subs,
                            subdivide_length=1.0,
                            debug_regions=debug_reg,
                        )
                        # Store on main thread to avoid races
                        def _cache_precomputed():
                            if generation == viewer_self._mesh_generation:
                                viewer_self._precomputed = precomputed
                        wx.CallAfter(_cache_precomputed)
                    except Exception as e:
                        print(f"Warning: precompute failed (will use full rebuild): {e}")
                if generation == viewer_self._mesh_generation:
                    progress("Ready")
            except Exception as e:
                print(f"Warning: background mesh build failed: {e}")
                progress(f"Build failed: {e}")

        threading.Thread(target=background_build, daemon=True).start()

        # Run validation (uses current state, doesn't need mesh results)
        self.run_validation(stiffeners)

    def _update_stiffener_status(self):
        """Return the board's stiffeners and describe them in the settings panel.

        Hidden stiffeners are returned too: they still matter for validation,
        and must be ready when the user shows them again.
        """
        grey, green, orange = (128, 128, 128), (0, 128, 0), (200, 100, 0)
        stiffeners = []
        if not self.pcb:
            text, colour = "(No PCB loaded)", grey
        elif not self.config.has_stiffener:
            text, colour = "(Set thickness > 0)", grey
        else:
            stiffeners = extract_stiffeners(self.pcb, self.config)
            if not self.cb_stiffeners.GetValue():
                text, colour = "(Display disabled)", grey
            elif stiffeners:
                counts = [(side, sum(1 for s in stiffeners if s.side == side))
                          for side in ("top", "bottom")]
                text = "Found: " + ", ".join(f"{n} {side}" for side, n in counts if n)
                colour = green
            else:
                layers = [self.config.stiffener_layer_top, self.config.stiffener_layer_bottom]
                text = f"No shapes on {', '.join(l for l in layers if l)}"
                colour = orange

        self.label_stiffener_status.SetLabel(text)
        self.label_stiffener_status.SetForegroundColour(wx.Colour(*colour))
        return stiffeners

    def on_fold_angle_changed(self, fold_index: int, angle: float):
        """Handle fold angle slider change.

        Uses the fast retransform path when precomputed data is available,
        skipping the expensive region splitting and triangulation.
        """
        if fold_index < len(self.folds):
            self.folds[fold_index].angle = math.radians(angle)
        # Also update the fold marker (used by mesh generation)
        if fold_index < len(self.fold_markers):
            self.fold_markers[fold_index].angle_degrees = angle

        if self._precomputed is not None:
            self._retransform_mesh()
        else:
            self.update_mesh()

    def _retransform_mesh(self):
        """Fast path: only retransform vertices using cached precomputed data.

        Skips region splitting, subdivision, and triangulation — only performs
        2D→3D vertex transformation with current fold angles.
        """
        if self.board_geometry is None or self._precomputed is None:
            self.update_mesh()
            return

        # Update fold definitions and markers with current slider values
        for i, slider in enumerate(self.fold_sliders):
            angle_deg = slider.get_angle()
            if i < len(self.folds):
                self.folds[i].angle = math.radians(angle_deg)
            if i < len(self.fold_markers):
                self.fold_markers[i].angle_degrees = angle_deg

        # Extract stiffeners
        stiffeners = self._update_stiffener_status()

        # Snapshot values for the background thread
        bend_enabled = self.cb_bend.GetValue() if hasattr(self, 'cb_bend') else True
        pcb_dir = os.path.dirname(self.pcb_filepath) if self.pcb_filepath else None
        num_subs = self.config.bend_subdivisions if hasattr(self, 'config') else 1
        board = self.board_geometry
        markers = list(self.fold_markers)
        pcb = self.pcb
        precomputed = self._precomputed

        show_3d = self.cb_3d_models.GetValue() if hasattr(self, 'cb_3d_models') else False
        show_comp = self.cb_components.GetValue() if hasattr(self, 'cb_components') else False
        visibility = {
            'board': True,
            'traces': self.cb_traces.GetValue() if hasattr(self, 'cb_traces') else False,
            'pads': self.cb_pads.GetValue() if hasattr(self, 'cb_pads') else False,
            'components': show_comp and not show_3d,
            '3d_models': show_3d,
            'stiffeners': self.cb_stiffeners.GetValue() if hasattr(self, 'cb_stiffeners') else True,
        }

        # If bend is disabled, fall back to full rebuild
        if not bend_enabled:
            self.update_mesh()
            return

        # Bump generation counter
        if not hasattr(self, '_mesh_generation'):
            self._mesh_generation = 0
        self._mesh_generation += 1
        generation = self._mesh_generation

        # Hidden layers keep their old shape, so they must be rebuilt when shown
        self._layers_built = {name for name, visible in visibility.items() if visible}

        viewer_self = self

        def background_retransform():
            try:
                meshes = retransform_all_layers(
                    precomputed, board, markers,
                    num_bend_subdivisions=num_subs,
                    apply_bend=bend_enabled,
                    stiffeners=stiffeners,
                    pcb_dir=pcb_dir,
                    pcb=pcb,
                    visibility=visibility,
                )

                for name, mesh in meshes.items():
                    if generation != viewer_self._mesh_generation:
                        return  # superseded by newer rebuild
                    def _deliver(n=name, m=mesh):
                        if generation != viewer_self._mesh_generation:
                            return
                        viewer_self.canvas.set_single_layer(
                            n, m, visibility.get(n, False)
                        )
                    wx.CallAfter(_deliver)
                if generation == viewer_self._mesh_generation:
                    viewer_self._set_status("Ready")
            except Exception as e:
                print(f"Warning: retransform failed, falling back to full rebuild: {e}")
                wx.CallAfter(viewer_self.update_mesh)

        threading.Thread(target=background_retransform, daemon=True).start()

        # Run validation
        self.run_validation(stiffeners)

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
                self.validation_text.SetLabel(f"⚠ {error_count} error(s), {warning_count} warning(s)")
                self.validation_text.SetForegroundColour(wx.Colour(220, 50, 50))
            else:
                self.validation_text.SetLabel(f"⚠ {warning_count} warning(s)")
                self.validation_text.SetForegroundColour(wx.Colour(220, 150, 0))

            # Show details
            details = []
            for w in result.warnings:
                if w.severity != "info":
                    prefix = "❌" if w.severity == "error" else "⚠"
                    details.append(f"{prefix} {w.message}")

            self.validation_details.SetValue("\n".join(details[:5]))  # Show max 5
            self.validation_details.Show()
        else:
            self.validation_text.SetLabel("✓ No issues detected")
            self.validation_text.SetForegroundColour(wx.Colour(0, 128, 0))
            self.validation_details.Hide()

        # Force layout update
        self.validation_text.GetParent().Layout()

    def on_wireframe_toggle(self, event):
        """Handle wireframe toggle."""
        self.canvas.set_wireframe(self.cb_wireframe.GetValue())

    def on_display_option_changed(self, event):
        """Toggle layer visibility.

        For each requested-visible layer:
        - If already built: flip visibility (cheap, instant, no blink).
        - If not yet built: spawn a focused rebuild of just that layer
          (so the rest of the scene stays on screen).
        Hidden layers: flip visibility to False; their content stays cached
        so re-enabling them later is instant.
        """
        if not self.canvas._layers:
            # First-ever build — full rebuild needed to bootstrap the scene.
            self.update_mesh()
            return

        show_3d = self.cb_3d_models.GetValue() if hasattr(self, 'cb_3d_models') else False
        show_comp = self.cb_components.GetValue() if hasattr(self, 'cb_components') else False
        new_vis = {
            'traces': self.cb_traces.GetValue() if hasattr(self, 'cb_traces') else False,
            'pads': self.cb_pads.GetValue() if hasattr(self, 'cb_pads') else False,
            'components': show_comp and not show_3d,
            '3d_models': show_3d,
            'stiffeners': self.cb_stiffeners.GetValue() if hasattr(self, 'cb_stiffeners') else True,
        }

        for name, want_visible in new_vis.items():
            if want_visible and name not in self._layers_built:
                # Layer was skipped on the last build. Build only this one,
                # leaving the rest of the canvas alone.
                self._rebuild_layer(name)
                # Continue: other layers can still flip visibility immediately.
            self.canvas.set_layer_visible(name, want_visible)

        # Update stiffener status label
        self._update_stiffener_status()

    def _rebuild_layer(self, name: str) -> None:
        """Build a single named layer in a background thread and deliver it.

        Reuses cached regions/active_regions/stiffeners from the last full
        build so we don't redo the (slow) region decomposition. Marks the
        layer as built when delivery succeeds. Status bar updates throughout.
        """
        if self._cached_regions is None or self._cached_active_regions is None:
            # No region cache yet — fall back to a full rebuild.
            self.update_mesh()
            return

        board = self.board_geometry
        markers = list(self.fold_markers)
        bend_enabled = self.cb_bend.GetValue() if hasattr(self, 'cb_bend') else True
        num_subs = self.config.bend_subdivisions if hasattr(self, 'config') else 1
        pcb_dir = os.path.dirname(self.pcb_filepath) if self.pcb_filepath else None
        pcb = self.pcb
        regions = self._cached_regions
        active_regions = self._cached_active_regions
        stiffeners = self._cached_stiffeners

        viewer_self = self
        progress = lambda text: viewer_self._set_status(text)
        # Capture a per-rebuild generation token so a fresh full update_mesh
        # supersedes this work cleanly.
        if not hasattr(self, '_mesh_generation'):
            self._mesh_generation = 0
        my_gen = self._mesh_generation

        builders = {
            'stiffeners': lambda: build_stiffeners_layer(board, regions, stiffeners, bend_enabled),
            'components': lambda: build_components_layer(board, active_regions),
            'pads': lambda: build_pads_layer(board, active_regions),
            'traces': lambda: build_traces_layer(board, active_regions, markers, num_subs),
            '3d_models': lambda: build_3d_models_layer(
                board, active_regions, pcb_dir, pcb, on_progress=progress
            ),
        }
        if name not in builders:
            return

        def worker():
            try:
                progress(f"Building {name}…")
                layer_mesh = builders[name]()

                def _deliver():
                    if my_gen != viewer_self._mesh_generation:
                        return  # superseded by a full rebuild
                    viewer_self.canvas.set_single_layer(
                        name, layer_mesh,
                        visible=True,
                    )
                    if layer_mesh and getattr(layer_mesh, 'vertices', None):
                        viewer_self._layers_built.add(name)
                    progress("Ready")
                wx.CallAfter(_deliver)
            except Exception as e:
                print(f"Warning: focused rebuild of {name} failed: {e}")
                progress(f"Build failed: {e}")

        threading.Thread(target=worker, daemon=True).start()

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

    def _set_fold_markers(self, markers, angles=None):
        """Replace the folds and their controls.

        Args:
            markers: Fold markers as read from the board
            angles: Angles to show instead of the board's, one per marker
        """
        self._board_angles = [m.angle_degrees for m in markers]
        for marker, angle in zip(markers, angles or []):
            marker.angle_degrees = angle
        self.fold_markers = markers
        self.folds = create_fold_definitions(markers)

        self.fold_sizer.Clear(delete_windows=True)
        self.fold_sliders = []
        self._add_fold_controls()
        self.fold_panel.Layout()
        self.fold_panel.FitInside()

    def _add_fold_controls(self):
        """Create one angle control per fold, or a hint when there are none."""
        for i, marker in enumerate(self.fold_markers):
            slider = FoldSlider(self.fold_panel, i, marker.angle_degrees,
                                self.on_fold_angle_changed, angle_label=marker.angle_label)
            self.fold_sliders.append(slider)
            self.fold_sizer.Add(slider, 0, wx.EXPAND | wx.ALL, 5)
        if not self.fold_markers:
            hint = wx.StaticText(self.fold_panel, label=(
                f"No fold markers found.\nAdd markers on the {self.config.marker_layer} layer."))
            self.fold_sizer.Add(hint, 0, wx.ALL, 10)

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
            self._set_fold_markers(markers, angles)
            self.update_mesh()
        except Exception as e:
            wx.MessageBox(f"Error refreshing the board:\n{e}", "Refresh Error",
                          wx.OK | wx.ICON_ERROR)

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
        # Use board layer for centering, or fall back to visible mesh
        board_layer = self.canvas._layers.get('board')
        if board_layer and board_layer['mesh'] and board_layer['mesh'].vertices:
            self.canvas._auto_center_camera(board_layer['mesh'].vertices)
        elif self.canvas.mesh and self.canvas.mesh.vertices:
            self.canvas._auto_center_camera(self.canvas.mesh.vertices)
        self.canvas.Refresh()


def show_viewer(
    board_geometry: BoardGeometry,
    fold_markers: list = None,
    standalone: bool = False,
    config: FlexConfig = None,
    pcb: KiCadPCB = None,
    pcb_filepath: str = None
):
    """
    Show the flex viewer window.

    Args:
        board_geometry: Board geometry to display
        fold_markers: List of fold markers
        standalone: If True, create wx.App (for standalone testing)
        config: Flex configuration (optional, uses defaults if not provided)
        pcb: Parsed KiCad PCB for layer queries (optional)
        pcb_filepath: Path to PCB file for saving settings (optional)
    """
    if standalone:
        app = wx.App()
        frame = FlexViewerFrame(
            None, board_geometry, fold_markers,
            config=config, pcb=pcb, pcb_filepath=pcb_filepath
        )
        frame.Show()
        app.MainLoop()
    else:
        frame = FlexViewerFrame(
            None, board_geometry, fold_markers,
            config=config, pcb=pcb, pcb_filepath=pcb_filepath
        )
        frame.Show()


# Standalone test
if __name__ == "__main__":
    from kicad_parser import KiCadPCB
    from markers import detect_fold_markers
    from geometry import extract_geometry
    from config import FlexConfig

    # Test with sample file
    import os
    test_file = os.path.join(os.path.dirname(__file__), "tests/test_data/with_fold.kicad_pcb")

    if os.path.exists(test_file):
        pcb = KiCadPCB.load(test_file)
        geom = extract_geometry(pcb)

        # Load or create config
        config = FlexConfig.load_for_pcb(test_file)

        # Detect markers on configured layer
        markers = detect_fold_markers(pcb, layer=config.marker_layer)

        print(f"Loaded: {test_file}")
        print(f"  Outline: {len(geom.outline)} vertices")
        print(f"  Folds: {len(markers)}")
        print(f"  User layers: {pcb.get_user_layers()}")
        print(f"  Config: flex={config.flex_thickness}mm, stiffener={config.stiffener_thickness}mm")

        show_viewer(geom, markers, standalone=True, config=config, pcb=pcb, pcb_filepath=test_file)
    else:
        print(f"Test file not found: {test_file}")
