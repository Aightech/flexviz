"""The window that opens before a STEP export: what to include, and what makes the file large."""

import os

import wx

try:
    from .step_weight import file_size_text
except ImportError:
    from step_weight import file_size_text

BLUE = wx.Colour(42, 120, 214)
ROWS = 12           # visible before the list scrolls


class WeightChart(wx.VListBox):
    """A list with a bar for each model file, the heaviest first."""

    def __init__(self, parent, on_select):
        super().__init__(parent, style=wx.BORDER_THEME)
        self.weights, self.total = [], 0
        self.Bind(wx.EVT_LISTBOX, lambda event: on_select(self.weights[event.GetSelection()]))
        self.Bind(wx.EVT_SIZE, self._on_size)
        self.SetMinSize((self.FromDIP(620), self.OnMeasureItem(0) * ROWS))

    def set_weights(self, weights, total: int):
        self.weights, self.total = weights, total
        self.SetItemCount(len(weights))
        self.SetSelection(wx.NOT_FOUND)
        self.Refresh()

    def _on_size(self, event):
        self.Refresh()  # the bars depend on the width
        event.Skip()

    def OnMeasureItem(self, index):
        return self.GetCharHeight() + self.FromDIP(8)

    def OnDrawItem(self, dc, rect, index):
        weight = self.weights[index]
        selected = self.IsSelected(index)
        text = wx.SYS_COLOUR_HIGHLIGHTTEXT if selected else wx.SYS_COLOUR_LISTBOXTEXT
        dc.SetFont(self.GetFont())
        dc.SetTextForeground(wx.SystemSettings.GetColour(text))
        gap = self.FromDIP(8)
        top = rect.y + (rect.height - dc.GetCharHeight()) // 2

        name_width = rect.width * 2 // 5
        name = wx.Control.Ellipsize(os.path.basename(weight.path), dc, wx.ELLIPSIZE_MIDDLE, name_width - gap)
        dc.DrawText(name, rect.x + gap, top)

        right = rect.right - gap
        for value, widest in ((f"{100 * weight.size / max(self.total, 1):.0f} %", "100 %"),
                              (file_size_text(weight.size), "888.8 MB"),
                              (f"× {len(weight.references)}" if weight.references else "", "× 888")):
            dc.DrawText(value, right - dc.GetTextExtent(value).width, top)
            right -= dc.GetTextExtent(widest).width + gap

        left = rect.x + name_width + gap
        longest = max(self.weights[0].size, 1)
        length = max(self.FromDIP(2), (right - left) * weight.size // longest)
        height = rect.height - self.FromDIP(10)
        dc.SetPen(wx.TRANSPARENT_PEN)
        dc.SetBrush(wx.Brush(dc.GetTextForeground() if selected else BLUE))
        dc.DrawRectangle(left, rect.y + (rect.height - height) // 2, length, height)


class StepOptions(wx.Dialog):
    """Asks which 3D models go in a STEP file, and shows how much each one adds."""

    def __init__(self, parent, weigh_models, board):
        """
        Args:
            weigh_models: Called with whether to include WRL models, returns a list of ModelWeight
            board: ModelWeight of the board itself
        """
        super().__init__(parent, title="STEP Export", style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER)
        self.weigh_models, self.board = weigh_models, board
        self.models = wx.CheckBox(self, label="Include 3D component models")
        self.models.SetValue(True)
        self.wrl = wx.CheckBox(self, label="Include models that only exist as WRL (larger file)")
        self.summary = wx.StaticText(self)
        self.summary.SetFont(self.summary.GetFont().Bold())
        self.chart = WeightChart(self, self._show_details)
        self.details = wx.TextCtrl(self, style=wx.TE_MULTILINE | wx.TE_READONLY,
                                   size=(-1, self.GetCharHeight() * 4 + self.FromDIP(10)))
        self.models.Bind(wx.EVT_CHECKBOX, self._on_change)
        self.wrl.Bind(wx.EVT_CHECKBOX, self._on_change)

        gap = self.FromDIP(10)
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(self.models, 0, wx.LEFT | wx.RIGHT | wx.TOP, gap)
        sizer.Add(self.wrl, 0, wx.ALL, gap)
        sizer.Add(self.summary, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, gap)
        sizer.Add(self.chart, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, gap)
        sizer.Add(self.details, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, gap)
        buttons = self.CreateStdDialogButtonSizer(wx.OK | wx.CANCEL)
        self.FindWindow(wx.ID_OK).SetLabel("Export…")
        sizer.Add(buttons, 0, wx.EXPAND | wx.ALL, gap)
        self._show_weights()
        self.SetSizerAndFit(sizer)
        self.CentreOnParent()

    def _on_change(self, event):
        self.wrl.Enable(self.models.GetValue())
        self._show_weights()

    def _show_weights(self):
        with wx.BusyCursor():
            models = self.weigh_models(self.wrl.GetValue()) if self.models.GetValue() else []
        weights = sorted([*models, self.board], key=lambda weight: -weight.size)
        total = sum(weight.size for weight in weights)
        parts = sum(len(weight.references) for weight in models)
        self.summary.SetLabel(f"About {file_size_text(total)}: the board"
                              + (f", and {len(models)} model files for {parts} placed models" if models else ""))
        self.chart.set_weights(weights, total)
        self.details.SetValue("Select a line to see where the file is and which components use it.")
        self.Layout()

    def _show_details(self, weight):
        text = weight.path
        if weight.references:
            text += "\nUsed by " + ", ".join(weight.references)
        self.details.SetValue(text)
