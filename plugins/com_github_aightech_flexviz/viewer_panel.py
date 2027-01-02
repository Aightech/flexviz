"""The controls of the viewer window."""

import wx

try:
    from .angle_row import GREY
    from .gl_canvas import GLCanvas
except ImportError:
    from angle_row import GREY
    from gl_canvas import GLCanvas

MOUSE_HELP = "Left drag: rotate   |   Middle drag: move   |   Scroll: zoom"


class ControlPanel:
    """Builds the controls of FlexViewerFrame.

    A bar at the top, the 3D view, and a sidebar with the folds, the settings
    and the design checks.
    """

    def init_ui(self):
        """Create all controls."""
        bar = self._make_top_bar()
        splitter = wx.SplitterWindow(self, style=wx.SP_LIVE_UPDATE | wx.SP_THIN_SASH)
        self.canvas = GLCanvas(splitter)
        sidebar = self._make_sidebar(splitter)

        everything = wx.BoxSizer(wx.VERTICAL)
        everything.Add(bar, 0, wx.EXPAND)
        everything.Add(wx.StaticLine(self), 0, wx.EXPAND)
        everything.Add(splitter, 1, wx.EXPAND)
        self.SetSizer(everything)

        scrollbar = wx.SystemSettings.GetMetric(wx.SYS_VSCROLL_X, self)
        sidebar_width = sidebar.GetBestSize().width + max(scrollbar, 0) + self.FromDIP(16)
        splitter.SplitVertically(self.canvas, sidebar)
        splitter.SetMinimumPaneSize(self.FromDIP(200))
        splitter.SetSashGravity(1.0)  # extra width goes to the 3D view
        width = max(self.FromDIP(780) + sidebar_width, bar.GetBestSize().width)
        self.SetClientSize(width, self.FromDIP(780))
        screen = wx.Display(max(0, wx.Display.GetFromWindow(self))).GetClientArea()
        self.SetSize(min(self.GetSize().width, screen.width), min(self.GetSize().height, screen.height))
        self.SetMinClientSize((min(bar.GetBestSize().width, screen.width), self.FromDIP(420)))
        self.Layout()
        splitter.SetSashPosition(-sidebar_width)

        # No controls for these, only for development
        self.cb_bend = wx.CheckBox(sidebar, label="Bend")
        self.cb_bend.SetValue(True)
        self.cb_bend.Hide()
        self.cb_debug_regions = wx.CheckBox(sidebar, label="Debug regions")
        self.cb_debug_regions.Hide()

    # -- top bar -----------------------------------------------------------------

    def _make_top_bar(self):
        bar = wx.Panel(self)
        row = wx.BoxSizer(wx.HORIZONTAL)
        gap = self.FromDIP(6)

        def button(label, tooltip, action):
            control = wx.Button(bar, label=label)
            control.SetToolTip(tooltip)
            control.Bind(wx.EVT_BUTTON, action)
            row.Add(control, 0, wx.ALIGN_CENTER_VERTICAL | wx.ALL, gap)
            return control

        def show(label, tooltip, checked=False, action=self.on_display_option_changed):
            box = wx.CheckBox(bar, label=label)
            box.SetToolTip(tooltip)
            box.SetValue(checked)
            box.Bind(wx.EVT_CHECKBOX, action)
            row.Add(box, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 2 * gap)
            return box

        button("Refresh", "Read the board again from KiCad", self.on_refresh)
        button("Reset view", "Show the whole board again", self.on_reset_view)
        row.AddSpacer(2 * gap)
        self.cb_traces = show("Traces", "Copper traces")
        self.cb_pads = show("Pads", "Pads and plated holes")
        self.cb_components = show("Boxes", "A simple box for each component. Hidden while 3D models are shown")
        self.cb_3d_models = show("3D models", "The 3D models of the components")
        self.cb_stiffeners = show("Stiffeners", "Stiffeners, from the layers chosen in the settings", checked=True)
        self.cb_wireframe = show("Wireframe", "Edges of all triangles", action=self.on_wireframe_toggle)
        row.AddStretchSpacer()
        self.btn_export = button("Export ▾", "Save the folded board as a STEP, OBJ or STL file", self._show_export_menu)
        bar.SetSizer(row)
        return bar

    def _show_export_menu(self, event):
        menu = wx.Menu()
        for label, action in (("STEP, for CAD tools…", self.on_export_step),
                              ("OBJ, for Blender and other 3D software…", self.on_export_obj),
                              ("STL, for 3D printing…", self.on_export_stl)):
            self.Bind(wx.EVT_MENU, action, menu.Append(wx.ID_ANY, label))
        self.btn_export.PopupMenu(menu, (0, self.btn_export.GetSize().height))
        menu.Destroy()

    # -- sidebar -----------------------------------------------------------------

    def _make_sidebar(self, parent):
        sidebar = wx.Panel(parent)
        self.pages = wx.Notebook(sidebar)

        page = wx.Panel(self.pages)
        self.fold_panel = wx.ScrolledWindow(page)
        self.fold_panel.SetScrollRate(0, self.FromDIP(12))
        self.fold_sizer = wx.BoxSizer(wx.VERTICAL)
        self.fold_panel.SetSizer(self.fold_sizer)
        self.btn_save_angles = wx.Button(page, label="Save angles to board")
        self.btn_save_angles.SetToolTip("Write the changed angles to the fold markers of the board in KiCad")
        self.btn_save_angles.Bind(wx.EVT_BUTTON, self.on_save_angles)
        self._add_fold_controls()
        rows = wx.BoxSizer(wx.VERTICAL)
        rows.Add(self.fold_panel, 1, wx.EXPAND)
        rows.Add(self.btn_save_angles, 0, wx.EXPAND | wx.ALL, self.FromDIP(10))
        page.SetSizer(rows)
        self.pages.AddPage(page, "Folds")
        self.pages.AddPage(self._make_settings(self.pages), "Settings")
        # Bold titles only get their real width once their page has been shown
        self.pages.Bind(wx.EVT_NOTEBOOK_PAGE_CHANGED, self._on_page_changed)

        column = wx.BoxSizer(wx.VERTICAL)
        column.Add(self.pages, 1, wx.EXPAND | wx.ALL, self.FromDIP(6))
        self._add_heading(sidebar, column, "Design checks")
        self.validation_text = wx.StaticText(sidebar, label="")
        column.Add(self.validation_text, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, self.FromDIP(10))
        self.validation_details = wx.TextCtrl(sidebar, style=wx.TE_MULTILINE | wx.TE_READONLY,
                                              size=(-1, self.FromDIP(110)))
        self.validation_details.Hide()
        column.Add(self.validation_details, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, self.FromDIP(10))
        sidebar.SetSizer(column)
        return sidebar

    def _on_page_changed(self, event):
        page = self.pages.GetCurrentPage()
        wx.CallAfter(lambda: page and page.Layout())
        event.Skip()

    def _add_heading(self, parent, sizer, text, hint=""):
        """Bold title of a group of controls, with an optional explanation in grey."""
        title = wx.StaticText(parent, label=text)
        title.SetFont(title.GetFont().Bold().Scaled(1.1))
        # wx still gives the width of normal text here, until the title has been shown
        title.SetMinSize((title.GetFullTextExtent(text, title.GetFont())[0] + self.FromDIP(4), -1))
        sizer.Add(title, 0, wx.LEFT | wx.RIGHT | wx.TOP, self.FromDIP(10))
        if hint:
            explanation = wx.StaticText(parent, label=hint)
            explanation.SetForegroundColour(GREY)
            sizer.Add(explanation, 0, wx.LEFT | wx.RIGHT, self.FromDIP(10))
        sizer.AddSpacer(self.FromDIP(6))

    def _make_settings(self, parent):
        page = wx.ScrolledWindow(parent)
        page.SetScrollRate(0, self.FromDIP(12))
        column = wx.BoxSizer(wx.VERTICAL)
        gap = self.FromDIP(8)
        grid = None

        def start_group(title):
            nonlocal grid
            self._add_heading(page, column, title)
            grid = wx.FlexGridSizer(cols=2, vgap=gap, hgap=2 * gap)
            grid.AddGrowableCol(1)
            column.Add(grid, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, self.FromDIP(10))

        def add(label, control, tooltip=""):
            grid.Add(wx.StaticText(page, label=label), 0, wx.ALIGN_CENTER_VERTICAL)
            grid.Add(control, 0, wx.EXPAND)
            control.SetToolTip(tooltip)
            return control

        def layer_choice(label, tooltip, layers, chosen, action):
            control = add(label, wx.Choice(page, choices=layers), tooltip)
            control.SetSelection(layers.index(chosen) if chosen in layers else 0)
            control.Bind(wx.EVT_CHOICE, action)
            return control

        start_group("Board")
        self.label_flex_thickness = add(
            "Thickness", wx.StaticText(page, label=f"{self.config.flex_thickness:.2f} mm"),
            "From KiCad's board setup")
        self.choice_marker_layer = layer_choice(
            "Marker layer", "Layer with the fold markers", self.available_layers,
            self.config.marker_layer, self.on_marker_layer_changed)
        self.spin_subdivisions = add(
            "Strips per bend", wx.SpinCtrl(page, value=str(self.config.bend_subdivisions), min=1, max=32),
            "Flat strips used to draw each bend. More looks smoother")
        self.spin_subdivisions.Bind(wx.EVT_SPINCTRL, self.on_settings_changed)

        start_group("Stiffeners")
        self.spin_stiffener_thickness = add(
            "Thickness (mm)", wx.SpinCtrlDouble(page, value=str(self.config.stiffener_thickness),
                                                min=0.0, max=2.0, inc=0.1),
            "Usually 0.1 to 0.3 mm")
        self.spin_stiffener_thickness.SetDigits(2)
        self.spin_stiffener_thickness.Bind(wx.EVT_SPINCTRLDOUBLE, self.on_settings_changed)
        layers = ["(none)"] + self.available_layers
        self.choice_stiffener_layer_top = layer_choice(
            "Top layer", "Layer with the outlines of the stiffeners on the top side", layers,
            self.config.stiffener_layer_top, self.on_settings_changed)
        self.choice_stiffener_layer_bottom = layer_choice(
            "Bottom layer", "Layer with the outlines of the stiffeners on the bottom side", layers,
            self.config.stiffener_layer_bottom, self.on_settings_changed)
        self.label_stiffener_status = wx.StaticText(page, label="")
        column.Add(self.label_stiffener_status, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, self.FromDIP(10))

        start_group("Design checks")
        self.spin_min_radius = add(
            "Minimum radius (× thickness)",
            wx.SpinCtrlDouble(page, value=str(self.config.min_bend_radius_factor), min=0.0, max=100.0, inc=0.5,
                              initial=self.config.min_bend_radius_factor),
            "Tighter bends give a warning, and an error below half of this. Ask your manufacturer for the limit. "
            "0 turns this check off")
        self.spin_min_radius.SetDigits(1)
        self.spin_min_radius.Bind(wx.EVT_SPINCTRLDOUBLE, self.on_limits_changed)
        self.label_min_radius = add("For this board", wx.StaticText(page, label=f"{self.config.min_bend_radius:.2f} mm"),
                                    "Minimum radius for the thickness of this board")
        self.cb_check_components = wx.CheckBox(page, label="Report components in bends")
        self.cb_check_components.SetValue(self.config.check_components)
        self.cb_check_components.Bind(wx.EVT_CHECKBOX, self.on_limits_changed)
        column.Add(self.cb_check_components, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, self.FromDIP(10))

        save = wx.Button(page, label="Save settings")
        save.SetToolTip("Keep these settings for this board")
        save.Bind(wx.EVT_BUTTON, self.on_save_settings)
        column.Add(save, 0, wx.ALL, self.FromDIP(10))
        page.SetSizer(column)
        return page
