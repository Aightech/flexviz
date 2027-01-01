"""Dialog asking for a fold's angle and radius, shared by the SWIG and IPC plugins."""

import math

import wx


class FoldParametersDialog(wx.Dialog):
    """Simple dialog for fold angle and radius - points come from selection."""

    def __init__(self, parent, line_length_mm):
        super().__init__(parent, title="Fold Parameters",
                         style=wx.DEFAULT_DIALOG_STYLE)

        panel = wx.Panel(self)
        main_sizer = wx.BoxSizer(wx.VERTICAL)

        # Show the detected line info
        info = wx.StaticText(
            panel,
            label=f"Fold line detected: {line_length_mm:.1f} mm"
        )
        font = info.GetFont()
        font.SetWeight(wx.FONTWEIGHT_BOLD)
        info.SetFont(font)
        main_sizer.Add(info, 0, wx.ALL, 10)

        # Angle
        angle_sizer = wx.BoxSizer(wx.HORIZONTAL)
        angle_label = wx.StaticText(panel, label="Fold Angle:")
        self.angle_ctrl = wx.SpinCtrlDouble(panel, value="90", min=-360, max=360, inc=5)
        self.angle_ctrl.SetDigits(2)
        angle_unit = wx.StaticText(panel, label="degrees")
        angle_sizer.Add(angle_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        angle_sizer.Add(self.angle_ctrl, 1, wx.RIGHT, 5)
        angle_sizer.Add(angle_unit, 0, wx.ALIGN_CENTER_VERTICAL)
        main_sizer.Add(angle_sizer, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 10)

        main_sizer.AddSpacer(10)

        # Radius
        radius_sizer = wx.BoxSizer(wx.HORIZONTAL)
        radius_label = wx.StaticText(panel, label="Bend Radius:")
        self.radius_ctrl = wx.SpinCtrlDouble(panel, value="1.0", min=0.1, max=50, inc=0.5)
        self.radius_ctrl.SetDigits(2)
        radius_unit = wx.StaticText(panel, label="mm")
        radius_sizer.Add(radius_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 5)
        radius_sizer.Add(self.radius_ctrl, 1, wx.RIGHT, 5)
        radius_sizer.Add(radius_unit, 0, wx.ALIGN_CENTER_VERTICAL)
        main_sizer.Add(radius_sizer, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 10)

        main_sizer.AddSpacer(5)

        # Zone width (calculated, read-only)
        self.zone_label = wx.StaticText(panel, label="Bend zone: 1.57 mm")
        self.zone_label.SetForegroundColour(wx.Colour(100, 100, 100))
        main_sizer.Add(self.zone_label, 0, wx.LEFT | wx.RIGHT, 10)

        main_sizer.AddSpacer(10)

        # Help text
        help_text = wx.StaticText(
            panel,
            label="+ angle = fold toward you\n"
                  "- angle = fold away from you"
        )
        help_text.SetForegroundColour(wx.Colour(100, 100, 100))
        main_sizer.Add(help_text, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        # Buttons
        btn_sizer = wx.StdDialogButtonSizer()
        ok_btn = wx.Button(panel, wx.ID_OK, "Create")
        cancel_btn = wx.Button(panel, wx.ID_CANCEL)
        btn_sizer.AddButton(ok_btn)
        btn_sizer.AddButton(cancel_btn)
        btn_sizer.Realize()
        main_sizer.Add(btn_sizer, 0, wx.EXPAND | wx.ALL, 10)

        panel.SetSizer(main_sizer)
        main_sizer.Fit(self)
        self.Centre()

        # Bind events
        self.angle_ctrl.Bind(wx.EVT_SPINCTRLDOUBLE, self._on_change)
        self.radius_ctrl.Bind(wx.EVT_SPINCTRLDOUBLE, self._on_change)
        self._update_zone_display()

    def _on_change(self, event):
        self._update_zone_display()

    def _update_zone_display(self):
        angle = abs(self.angle_ctrl.GetValue())
        radius = self.radius_ctrl.GetValue()
        if angle > 0.1:
            zone = radius * math.radians(angle)
            self.zone_label.SetLabel(f"Bend zone: {zone:.2f} mm")
        else:
            self.zone_label.SetLabel("Bend zone: -- (flat)")

    def get_result(self):
        return self.angle_ctrl.GetValue(), self.radius_ctrl.GetValue()
