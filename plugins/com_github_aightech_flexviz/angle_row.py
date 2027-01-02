"""One line of controls that sets an angle: a slider and a number."""

import wx

GREY = wx.Colour(128, 128, 128)
GREEN = wx.Colour(40, 167, 69)
ORANGE = wx.Colour(224, 150, 20)
RED = wx.Colour(214, 57, 57)

LIMIT = 360.0           # degrees
USUAL_LIMIT = 180       # range of the slider, unless the angle is larger
STATUS_COLOURS = {"green": GREEN, "yellow": ORANGE, "red": RED}


def text_width(window, texts) -> int:
    """Width that fits the longest of some texts."""
    return max((window.GetTextExtent(text).width for text in texts), default=0)


class AngleRow(wx.Panel):
    """Sets the angle of a fold, or of all folds that share a name."""

    def __init__(self, parent, title: str, angle: float, on_change, note: str = "",
                 title_width: int = -1, note_width: int = -1, bold: bool = False):
        """
        Args:
            on_change: Called with the angle when the user changes it
            note: Small text at the end, for example the name of the angle
            title_width, note_width: Shared by all rows, so that they line up
        """
        super().__init__(parent)
        self.on_change = on_change
        self.note = note
        self.differs = False
        self._angle = angle

        self.status = wx.StaticText(self, label="●")
        self.status.SetForegroundColour(GREEN)
        self.status.Show(not bold)
        name = wx.StaticText(self, label=title)
        if bold:
            name.SetFont(name.GetFont().Bold())
        name.SetMinSize((max(title_width, name.GetBestSize().width), -1))

        self.slider = wx.Slider(self, minValue=-USUAL_LIMIT, maxValue=USUAL_LIMIT, size=(self.FromDIP(130), -1))
        self.field = wx.TextCtrl(self, style=wx.TE_PROCESS_ENTER | wx.TE_RIGHT,
                                 size=(text_width(self, ["-360.00"]) + self.FromDIP(18), -1))
        self.field.SetToolTip("Degrees, from -360 to 360. Positive folds toward you.\n"
                              "Press Enter to apply, or use the up and down keys.")
        self.note_text = wx.StaticText(self, label=note)
        self.note_text.SetForegroundColour(GREY)
        self.note_text.SetMinSize((max(note_width, self.note_text.GetBestSize().width), -1))

        row = wx.BoxSizer(wx.HORIZONTAL)
        gap, middle = self.FromDIP(6), wx.ALIGN_CENTER_VERTICAL
        row.Add(self.status, 0, middle | wx.RIGHT, gap)
        row.Add(name, 0, middle | wx.RIGHT, gap)
        row.Add(self.slider, 1, middle | wx.RIGHT, gap)
        row.Add(self.field, 0, middle)
        row.Add(wx.StaticText(self, label="°"), 0, middle | wx.RIGHT, gap)
        row.Add(self.note_text, 0, middle)
        self.SetSizer(row)
        self.set_angle(angle)

        self.slider.Bind(wx.EVT_SLIDER, lambda event: self._change(float(self.slider.GetValue())))
        self.slider.Bind(wx.EVT_MOUSEWHEEL, self._scroll_the_list)
        self.field.Bind(wx.EVT_TEXT_ENTER, self._on_typed)
        self.field.Bind(wx.EVT_KILL_FOCUS, self._on_typed)
        self.field.Bind(wx.EVT_KEY_DOWN, self._on_key)

    def get_angle(self) -> float:
        """Angle in degrees."""
        return self._angle

    def set_angle(self, angle: float):
        """Show an angle, without calling on_change."""
        self._angle = angle
        limit = max(USUAL_LIMIT, int(abs(angle) + 0.999))
        if limit > self.slider.GetMax():
            self.slider.SetRange(-limit, limit)
        self.slider.SetValue(round(angle))
        self._shown = f"{angle:.2f}".rstrip("0").rstrip(".")
        self.field.ChangeValue(self._shown)

    def set_status(self, status: str, tooltip: str = ""):
        """Colour the dot: 'green', 'yellow' or 'red'."""
        self.status.SetForegroundColour(STATUS_COLOURS.get(status, GREEN))
        self.status.SetToolTip(tooltip)
        self.status.Refresh()

    def set_differs(self, differs: bool):
        """Mark a fold whose angle is no longer the one that its name gives."""
        if differs == self.differs:
            return
        self.differs = differs
        self.note_text.SetLabel(f"≠ {self.note}" if differs else self.note)
        self.note_text.SetForegroundColour(ORANGE if differs else GREY)
        self.note_text.SetToolTip(f"Changed on its own. Follows {self.note} again when you change that." if differs else "")

    def _change(self, angle: float):
        angle = max(-LIMIT, min(LIMIT, angle))
        changed = angle != self._angle
        self.set_angle(angle)
        if changed:
            self.on_change(angle)

    def _on_typed(self, event):
        text = self.field.GetValue()
        try:
            if text != self._shown:  # the field shows fewer decimals than the angle has
                self._change(float(text.replace("°", "").replace(",", ".").strip()))
        except ValueError:
            self.set_angle(self._angle)  # not a number: show the old one again
        if event.GetEventType() == wx.wxEVT_KILL_FOCUS:
            event.Skip()

    def _on_key(self, event):
        step = {wx.WXK_UP: 1, wx.WXK_DOWN: -1}.get(event.GetKeyCode())
        if step:
            self._change(self._angle + step * (10 if event.ShiftDown() else 1))
        else:
            event.Skip()

    def _scroll_the_list(self, event):
        """Scroll the list of folds, where the slider would change the angle."""
        window = self.GetParent()
        if isinstance(window, wx.ScrolledWindow):
            x, y = window.GetViewStart()
            window.Scroll(x, max(0, y - 3 * (1 if event.GetWheelRotation() > 0 else -1)))
