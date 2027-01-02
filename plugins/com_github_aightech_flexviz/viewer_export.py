"""The export buttons of the viewer window."""

import os

import wx


try:
    from .stiffener import extract_stiffeners
except ImportError:
    from stiffener import extract_stiffeners

try:
    from .step_export import board_to_step_native
    from .step_models import describe_left_out, models_not_exported
    from .step_options import StepOptions
    from .step_weight import ModelWeight, board_weight, model_weights
except ImportError:
    from step_export import board_to_step_native
    from step_models import describe_left_out, models_not_exported
    from step_options import StepOptions
    from step_weight import ModelWeight, board_weight, model_weights


class ExportActions:
    """Export buttons of FlexViewerFrame."""

    def on_export_obj(self, event):
        """Export to OBJ file."""
        mesh = self.canvas.get_visible_mesh()
        if mesh is None:
            wx.MessageBox("No mesh to export.", "Export Error", wx.OK | wx.ICON_WARNING)
            return

        with wx.FileDialog(
            self,
            "Export OBJ",
            wildcard="OBJ files (*.obj)|*.obj",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT
        ) as dialog:
            if dialog.ShowModal() == wx.ID_OK:
                path = dialog.GetPath()
                mesh.to_obj(path)
                wx.MessageBox(f"Exported to:\n{path}", "Export Complete", wx.OK | wx.ICON_INFORMATION)

    def on_export_stl(self, event):
        """Export to STL file."""
        mesh = self.canvas.get_visible_mesh()
        if mesh is None:
            wx.MessageBox("No mesh to export.", "Export Error", wx.OK | wx.ICON_WARNING)
            return

        with wx.FileDialog(
            self,
            "Export STL",
            wildcard="STL files (*.stl)|*.stl",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT
        ) as dialog:
            if dialog.ShowModal() == wx.ID_OK:
                path = dialog.GetPath()
                mesh.to_stl(path)
                wx.MessageBox(f"Exported to:\n{path}", "Export Complete", wx.OK | wx.ICON_INFORMATION)

    def on_export_step(self, event):
        """Export to STEP file."""
        if self.board_geometry is None:
            wx.MessageBox("No board geometry to export.", "Export Error", wx.OK | wx.ICON_WARNING)
            return
        with self.step_options() as options:
            if options.ShowModal() != wx.ID_OK:
                return
            models, wrl = options.models.GetValue(), options.wrl.GetValue()
        with wx.FileDialog(
            self,
            "Export STEP",
            wildcard="STEP files (*.step;*.stp)|*.step;*.stp",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT
        ) as dialog:
            if dialog.ShowModal() != wx.ID_OK:
                return
            path = dialog.GetPath()

        with wx.BusyCursor():
            saved, text = self.export_step(path, models, wrl)
        if saved:
            wx.MessageBox(text, "Export Complete", wx.OK | wx.ICON_INFORMATION)
        else:
            wx.MessageBox(text, "Export Error", wx.OK | wx.ICON_ERROR)

    def step_options(self) -> StepOptions:
        """The window that asks what to export, and shows what makes the file large."""
        with wx.BusyCursor():
            board = ModelWeight("Board and stiffeners", [], board_weight(
                self.board_geometry, self.fold_markers or [], self._stiffeners_to_export()))
            return StepOptions(
                self, lambda wrl: model_weights(self.board_geometry, self._board_folder(), self.pcb, wrl), board)

    def _board_folder(self):
        return os.path.dirname(self.pcb_filepath) if self.pcb_filepath else None

    def _stiffeners_to_export(self):
        return extract_stiffeners(self.pcb, self.config) if self.pcb and self.config.has_stiffener else []

    def export_step(self, path: str, include_models: bool, include_wrl: bool):
        """Write the STEP file. Returns whether it worked, and a text for the user."""
        folder, problems = self._board_folder(), []
        if not board_to_step_native(self.board_geometry, self.fold_markers or [], path, pcb=self.pcb,
                                    stiffeners=self._stiffeners_to_export(), pcb_dir=folder, include_models=include_models,
                                    include_wrl_models=include_wrl, problems=problems):
            return False, "STEP export failed.\n\n" + "\n".join(problems)
        text = f"Exported to:\n{path}"
        if include_models:
            text += describe_left_out(models_not_exported(self.board_geometry, folder, self.pcb, include_wrl))
        return True, text
