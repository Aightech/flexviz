"""The controls of the viewer window."""

import wx

try:
    from .gl_canvas import GLCanvas
except ImportError:
    from gl_canvas import GLCanvas


class FoldSlider(wx.Panel):
    """A labeled control for setting fold angle."""

    def __init__(self, parent, fold_index: int, initial_angle: float, callback,
                 angle_label: str = ""):
        super().__init__(parent)

        self.fold_index = fold_index
        self.callback = callback

        # Layout
        sizer = wx.BoxSizer(wx.HORIZONTAL)

        # Status indicator (colored circle)
        self.status_indicator = wx.StaticText(self, label="●", size=(15, -1))
        self.status_indicator.SetForegroundColour(wx.Colour(0, 180, 0))  # Default green
        sizer.Add(self.status_indicator, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 3)

        # Label
        self.label = wx.StaticText(self, label=f"Fold {fold_index + 1}:")
        sizer.Add(self.label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)

        # Spin control (-360 to 360 degrees)
        self.spin = wx.SpinCtrlDouble(
            self,
            value=str(initial_angle),
            min=-360.0,
            max=360.0,
            inc=1.0,
            size=(80, -1)
        )
        self.spin.SetDigits(1)
        self.spin.SetToolTip("Bend angle in degrees (positive = fold toward viewer)")
        sizer.Add(self.spin, 0, wx.RIGHT, 5)

        # Degree symbol
        sizer.Add(wx.StaticText(self, label="°"), 0, wx.ALIGN_CENTER_VERTICAL)

        # Variable/formula label (shown when angle comes from an expression)
        if angle_label:
            var_label = wx.StaticText(self, label=f"({angle_label})")
            var_label.SetForegroundColour(wx.Colour(100, 100, 180))
            var_label.SetToolTip(f"Expression: {angle_label}")
            sizer.Add(var_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 5)

        self.SetSizer(sizer)

        # Bind event
        self.spin.Bind(wx.EVT_SPINCTRLDOUBLE, self.on_spin)

    def on_spin(self, event):
        """Handle spin control change."""
        value = self.spin.GetValue()
        self.callback(self.fold_index, value)

    def get_angle(self) -> float:
        """Get current angle in degrees."""
        return self.spin.GetValue()

    def set_angle(self, angle: float):
        """Set angle in degrees."""
        self.spin.SetValue(angle)

    def set_status(self, status: str, tooltip: str = ""):
        """Set the status indicator color: 'green', 'yellow', or 'red'."""
        colors = {
            "green": wx.Colour(0, 180, 0),
            "yellow": wx.Colour(220, 180, 0),
            "red": wx.Colour(220, 50, 50),
        }
        self.status_indicator.SetForegroundColour(colors.get(status, colors["green"]))
        if tooltip:
            self.status_indicator.SetToolTip(tooltip)
        self.Refresh()


class ControlPanel:
    """Builds the controls of FlexViewerFrame."""

    def init_ui(self):
        """Initialize the UI."""
        # Main splitter
        splitter = wx.SplitterWindow(self)

        # Left panel - 3D view
        self.canvas = GLCanvas(splitter)

        # Right panel - controls (two columns)
        control_panel = wx.ScrolledWindow(splitter)
        control_panel.SetScrollRate(10, 10)
        control_columns = wx.BoxSizer(wx.HORIZONTAL)

        # Left column - Fold angles
        left_column = wx.BoxSizer(wx.VERTICAL)

        # Fold angle controls
        fold_box = wx.StaticBox(control_panel, label="Fold Angles")
        fold_sizer = wx.StaticBoxSizer(fold_box, wx.VERTICAL)
        self.fold_panel = control_panel  # Store reference for refresh
        self.fold_sizer = fold_sizer  # Store reference for refresh

        self._add_fold_controls()

        left_column.Add(fold_sizer, 0, wx.EXPAND | wx.ALL, 5)
        control_columns.Add(left_column, 0, wx.EXPAND)

        # Right column - Settings and options
        right_column = wx.BoxSizer(wx.VERTICAL)

        # Hidden controls (keep as attributes but don't show)
        self.cb_bend = wx.CheckBox(control_panel, label="Bend")
        self.cb_bend.SetValue(True)
        self.cb_bend.Hide()

        self.cb_debug_regions = wx.CheckBox(control_panel, label="Debug Regions")
        self.cb_debug_regions.SetValue(False)
        self.cb_debug_regions.Hide()

        # Display options
        display_box = wx.StaticBox(control_panel, label="Display Options")
        display_sizer = wx.StaticBoxSizer(display_box, wx.VERTICAL)

        self.cb_wireframe = wx.CheckBox(control_panel, label="Show Wireframe")
        self.cb_wireframe.SetToolTip("Display mesh edges as wireframe overlay")
        self.cb_wireframe.Bind(wx.EVT_CHECKBOX, self.on_wireframe_toggle)
        display_sizer.Add(self.cb_wireframe, 0, wx.ALL, 3)

        self.cb_traces = wx.CheckBox(control_panel, label="Show Traces")
        self.cb_traces.SetToolTip("Display copper traces on the PCB")
        self.cb_traces.SetValue(False)
        self.cb_traces.Bind(wx.EVT_CHECKBOX, self.on_display_option_changed)
        display_sizer.Add(self.cb_traces, 0, wx.ALL, 3)

        self.cb_pads = wx.CheckBox(control_panel, label="Show Pads")
        self.cb_pads.SetToolTip("Display component pads and through-holes")
        self.cb_pads.SetValue(False)
        self.cb_pads.Bind(wx.EVT_CHECKBOX, self.on_display_option_changed)
        display_sizer.Add(self.cb_pads, 0, wx.ALL, 3)

        self.cb_components = wx.CheckBox(control_panel, label="Show Components")
        self.cb_components.SetToolTip("Display component bounding boxes (simple 3D representation)")
        self.cb_components.SetValue(False)
        self.cb_components.Bind(wx.EVT_CHECKBOX, self.on_display_option_changed)
        display_sizer.Add(self.cb_components, 0, wx.ALL, 3)

        self.cb_stiffeners = wx.CheckBox(control_panel, label="Show Stiffeners")
        self.cb_stiffeners.SetToolTip("Display stiffener regions from configured layers")
        self.cb_stiffeners.SetValue(True)
        self.cb_stiffeners.Bind(wx.EVT_CHECKBOX, self.on_display_option_changed)
        display_sizer.Add(self.cb_stiffeners, 0, wx.ALL, 3)

        self.cb_3d_models = wx.CheckBox(control_panel, label="Show 3D Models")
        self.cb_3d_models.SetToolTip("Load and display 3D models from component footprints (slower)")
        self.cb_3d_models.SetValue(False)
        self.cb_3d_models.Bind(wx.EVT_CHECKBOX, self.on_display_option_changed)
        display_sizer.Add(self.cb_3d_models, 0, wx.ALL, 3)

        right_column.Add(display_sizer, 0, wx.EXPAND | wx.ALL, 5)

        # PCB Settings
        settings_box = wx.StaticBox(control_panel, label="PCB Settings")
        settings_sizer = wx.StaticBoxSizer(settings_box, wx.VERTICAL)

        # PCB thickness (read-only, from board settings)
        flex_sizer = wx.BoxSizer(wx.HORIZONTAL)
        flex_sizer.Add(wx.StaticText(control_panel, label="PCB thickness:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        self.label_flex_thickness = wx.StaticText(control_panel, label=f"{self.config.flex_thickness:.2f} mm")
        self.label_flex_thickness.SetFont(self.label_flex_thickness.GetFont().Bold())
        flex_sizer.Add(self.label_flex_thickness, 0, wx.ALIGN_CENTER_VERTICAL)
        settings_sizer.Add(flex_sizer, 0, wx.ALL, 3)

        # Bend subdivisions
        subdiv_sizer = wx.BoxSizer(wx.HORIZONTAL)
        subdiv_sizer.Add(wx.StaticText(control_panel, label="Bend quality:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        self.spin_subdivisions = wx.SpinCtrl(
            control_panel,
            value=str(self.config.bend_subdivisions),
            min=1, max=32
        )
        self.spin_subdivisions.SetToolTip("Number of segments in bend zones (higher = smoother curves)")
        self.spin_subdivisions.Bind(wx.EVT_SPINCTRL, self.on_settings_changed)
        subdiv_sizer.Add(self.spin_subdivisions, 0, wx.RIGHT, 3)
        subdiv_sizer.Add(wx.StaticText(control_panel, label="strips"), 0, wx.ALIGN_CENTER_VERTICAL)
        settings_sizer.Add(subdiv_sizer, 0, wx.ALL, 3)

        # Marker layer selection
        marker_sizer = wx.BoxSizer(wx.HORIZONTAL)
        marker_sizer.Add(wx.StaticText(control_panel, label="Marker layer:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        self.choice_marker_layer = wx.Choice(control_panel, choices=self.available_layers)
        self.choice_marker_layer.SetToolTip("Layer containing fold marker lines and dimensions")
        if self.config.marker_layer in self.available_layers:
            self.choice_marker_layer.SetSelection(self.available_layers.index(self.config.marker_layer))
        else:
            self.choice_marker_layer.SetSelection(0)  # Default to first layer
        self.choice_marker_layer.Bind(wx.EVT_CHOICE, self.on_marker_layer_changed)
        marker_sizer.Add(self.choice_marker_layer, 0)
        settings_sizer.Add(marker_sizer, 0, wx.ALL, 3)

        right_column.Add(settings_sizer, 0, wx.EXPAND | wx.ALL, 5)

        # Stiffener Settings
        stiffener_box = wx.StaticBox(control_panel, label="Stiffener")
        stiffener_sizer = wx.StaticBoxSizer(stiffener_box, wx.VERTICAL)

        # Stiffener thickness
        stiff_thick_sizer = wx.BoxSizer(wx.HORIZONTAL)
        stiff_thick_sizer.Add(wx.StaticText(control_panel, label="Thickness:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        self.spin_stiffener_thickness = wx.SpinCtrlDouble(
            control_panel,
            value=str(self.config.stiffener_thickness),
            min=0.0, max=2.0, inc=0.1
        )
        self.spin_stiffener_thickness.SetDigits(2)
        self.spin_stiffener_thickness.SetToolTip("Thickness of stiffener material in mm (typically 0.1-0.3mm)")
        self.spin_stiffener_thickness.Bind(wx.EVT_SPINCTRLDOUBLE, self.on_settings_changed)
        stiff_thick_sizer.Add(self.spin_stiffener_thickness, 0, wx.RIGHT, 3)
        stiff_thick_sizer.Add(wx.StaticText(control_panel, label="mm"), 0, wx.ALIGN_CENTER_VERTICAL)
        stiffener_sizer.Add(stiff_thick_sizer, 0, wx.ALL, 3)

        # Top stiffener layer
        layer_choices_with_none = ["(none)"] + self.available_layers
        stiff_top_sizer = wx.BoxSizer(wx.HORIZONTAL)
        stiff_top_sizer.Add(wx.StaticText(control_panel, label="Top layer:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        self.choice_stiffener_layer_top = wx.Choice(control_panel, choices=layer_choices_with_none)
        self.choice_stiffener_layer_top.SetToolTip("Layer containing stiffener outlines for top side of PCB")
        if self.config.stiffener_layer_top and self.config.stiffener_layer_top in self.available_layers:
            self.choice_stiffener_layer_top.SetSelection(self.available_layers.index(self.config.stiffener_layer_top) + 1)
        else:
            self.choice_stiffener_layer_top.SetSelection(0)  # (none)
        self.choice_stiffener_layer_top.Bind(wx.EVT_CHOICE, self.on_settings_changed)
        stiff_top_sizer.Add(self.choice_stiffener_layer_top, 0)
        stiffener_sizer.Add(stiff_top_sizer, 0, wx.ALL, 3)

        # Bottom stiffener layer
        stiff_bottom_sizer = wx.BoxSizer(wx.HORIZONTAL)
        stiff_bottom_sizer.Add(wx.StaticText(control_panel, label="Bottom layer:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        self.choice_stiffener_layer_bottom = wx.Choice(control_panel, choices=layer_choices_with_none)
        self.choice_stiffener_layer_bottom.SetToolTip("Layer containing stiffener outlines for bottom side of PCB")
        if self.config.stiffener_layer_bottom and self.config.stiffener_layer_bottom in self.available_layers:
            self.choice_stiffener_layer_bottom.SetSelection(self.available_layers.index(self.config.stiffener_layer_bottom) + 1)
        else:
            self.choice_stiffener_layer_bottom.SetSelection(0)  # (none)
        self.choice_stiffener_layer_bottom.Bind(wx.EVT_CHOICE, self.on_settings_changed)
        stiff_bottom_sizer.Add(self.choice_stiffener_layer_bottom, 0)
        stiffener_sizer.Add(stiff_bottom_sizer, 0, wx.ALL, 3)

        # Stiffener status label
        self.label_stiffener_status = wx.StaticText(control_panel, label="")
        self.label_stiffener_status.SetForegroundColour(wx.Colour(128, 128, 128))
        stiffener_sizer.Add(self.label_stiffener_status, 0, wx.LEFT | wx.BOTTOM, 5)

        right_column.Add(stiffener_sizer, 0, wx.EXPAND | wx.ALL, 5)

        # Validation Panel
        validation_box = wx.StaticBox(control_panel, label="Validation")
        validation_sizer = wx.StaticBoxSizer(validation_box, wx.VERTICAL)

        self.validation_text = wx.StaticText(control_panel, label="No issues detected")
        self.validation_text.SetForegroundColour(wx.Colour(0, 128, 0))
        validation_sizer.Add(self.validation_text, 0, wx.ALL, 5)

        # Validation details (hidden by default, shown when there are issues)
        self.validation_details = wx.TextCtrl(
            control_panel,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_NO_VSCROLL,
            size=(-1, 60)
        )
        self.validation_details.Hide()
        validation_sizer.Add(self.validation_details, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 5)

        right_column.Add(validation_sizer, 0, wx.EXPAND | wx.ALL, 5)

        # Buttons
        btn_sizer = wx.BoxSizer(wx.HORIZONTAL)

        btn_refresh = wx.Button(control_panel, label="Refresh")
        btn_refresh.SetToolTip("Reload PCB data from file and regenerate mesh")
        btn_refresh.Bind(wx.EVT_BUTTON, self.on_refresh)
        btn_sizer.Add(btn_refresh, 1, wx.ALL, 3)

        btn_reset = wx.Button(control_panel, label="Reset View")
        btn_reset.SetToolTip("Reset camera to default position and zoom")
        btn_reset.Bind(wx.EVT_BUTTON, self.on_reset_view)
        btn_sizer.Add(btn_reset, 1, wx.ALL, 3)

        left_column.Add(btn_sizer, 0, wx.EXPAND | wx.ALL, 2)

        # Export buttons - row 1
        export_sizer = wx.BoxSizer(wx.HORIZONTAL)

        btn_export_obj = wx.Button(control_panel, label="Export OBJ")
        btn_export_obj.SetToolTip("Export mesh to Wavefront OBJ format (for Blender, etc.)")
        btn_export_obj.Bind(wx.EVT_BUTTON, self.on_export_obj)
        export_sizer.Add(btn_export_obj, 1, wx.ALL, 3)

        btn_export_stl = wx.Button(control_panel, label="Export STL")
        btn_export_stl.SetToolTip("Export mesh to STL format (for 3D printing)")
        btn_export_stl.Bind(wx.EVT_BUTTON, self.on_export_stl)
        export_sizer.Add(btn_export_stl, 1, wx.ALL, 3)

        left_column.Add(export_sizer, 0, wx.EXPAND | wx.ALL, 2)

        # Export buttons - row 2 (STEP)
        export_sizer2 = wx.BoxSizer(wx.HORIZONTAL)

        btn_export_step = wx.Button(control_panel, label="Export STEP")
        btn_export_step.SetToolTip("Export to STEP format for CAD tools")
        btn_export_step.Bind(wx.EVT_BUTTON, self.on_export_step)
        export_sizer2.Add(btn_export_step, 1, wx.ALL, 3)

        left_column.Add(export_sizer2, 0, wx.EXPAND | wx.ALL, 2)

        # Save settings button
        btn_save_settings = wx.Button(control_panel, label="Save Settings")
        btn_save_settings.SetToolTip("Save current settings to PCB config file for future sessions")
        btn_save_settings.Bind(wx.EVT_BUTTON, self.on_save_settings)
        left_column.Add(btn_save_settings, 0, wx.ALL | wx.EXPAND, 5)

        # Help text
        help_text = wx.StaticText(control_panel, label=(
            "Controls:\n"
            "  Left drag: Rotate\n"
            "  Middle drag: Pan\n"
            "  Scroll: Zoom"
        ))
        left_column.Add(help_text, 0, wx.ALL, 5)

        # Add right column to control_columns
        control_columns.Add(right_column, 1, wx.EXPAND)

        control_panel.SetSizer(control_columns)

        # Set up splitter
        splitter.SplitVertically(self.canvas, control_panel)
        splitter.SetMinimumPaneSize(200)
        splitter.SetSashGravity(1.0)  # extra width goes to the 3D view
        scrollbar = wx.SystemSettings.GetMetric(wx.SYS_VSCROLL_X, self)
        controls_width = control_columns.GetMinSize().width + max(scrollbar, 0) + 10
        self.SetClientSize(700 + controls_width, 720)
        splitter.SetSashPosition(-controls_width)
