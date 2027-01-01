"""The export buttons of the viewer window."""

import os

import wx


try:
    from .stiffener import extract_stiffeners
except ImportError:
    from stiffener import extract_stiffeners

try:
    from .step_export import board_to_step_native
except ImportError:
    from step_export import board_to_step_native

# OCP backend (preferred when available — exact B-Rep via build123d)
try:
    from .step_export_ocp import board_to_step_ocp, is_ocp_available
except ImportError:
    try:
        from step_export_ocp import board_to_step_ocp, is_ocp_available
    except ImportError:
        def board_to_step_ocp(*a, **kw):
            raise ImportError("build123d required")
        def is_ocp_available():
            return False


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

        with wx.FileDialog(
            self,
            "Export STEP",
            wildcard="STEP files (*.step;*.stp)|*.step;*.stp",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT
        ) as dialog:
            if dialog.ShowModal() == wx.ID_OK:
                path = dialog.GetPath()

                # Show options dialog
                include_models = False
                include_wrl = False
                opts = wx.Dialog(self, title="STEP Export Options", size=(320, 160))
                sizer = wx.BoxSizer(wx.VERTICAL)
                cb_models = wx.CheckBox(opts, label="Include 3D component models")
                cb_wrl = wx.CheckBox(opts, label="Include WRL-only models (no STEP equivalent)")
                cb_wrl.Enable(False)
                cb_models.Bind(wx.EVT_CHECKBOX,
                               lambda e: cb_wrl.Enable(cb_models.IsChecked()))
                sizer.Add(cb_models, 0, wx.ALL, 10)
                sizer.Add(cb_wrl, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)
                btn_sizer = opts.CreateStdDialogButtonSizer(wx.OK | wx.CANCEL)
                sizer.Add(btn_sizer, 0, wx.EXPAND | wx.ALL, 10)
                opts.SetSizer(sizer)
                opts.Fit()
                if opts.ShowModal() != wx.ID_OK:
                    opts.Destroy()
                    return
                include_models = cb_models.IsChecked()
                include_wrl = cb_wrl.IsChecked()
                opts.Destroy()

                pcb_dir = os.path.dirname(self.pcb_filepath) if self.pcb_filepath else None

                wx.BeginBusyCursor()
                try:
                    stiffeners = None
                    if hasattr(self, 'pcb') and self.pcb and hasattr(self, 'config') and self.config.has_stiffener:
                        stiffeners = extract_stiffeners(self.pcb, self.config)

                    # Prefer OCP backend when in IPC mode (out-of-process)
                    export_fn = board_to_step_native
                    if is_ocp_available() and getattr(self, 'kicad_ipc', None):
                        export_fn = board_to_step_ocp

                    success = export_fn(
                        self.board_geometry,
                        self.fold_markers or [],
                        path,
                        config=getattr(self, 'config', None),
                        pcb=getattr(self, 'pcb', None),
                        stiffeners=stiffeners,
                        pcb_dir=pcb_dir,
                        include_models=include_models,
                        include_wrl_models=include_wrl,
                    )
                    if success:
                        wx.MessageBox(f"Exported to:\n{path}", "Export Complete", wx.OK | wx.ICON_INFORMATION)
                    else:
                        wx.MessageBox("STEP export failed.", "Export Error", wx.OK | wx.ICON_ERROR)
                except Exception as e:
                    import traceback
                    err_msg = f"STEP export error:\n\n{e}\n\n{traceback.format_exc()}"
                    wx.MessageBox(err_msg, "Export Error", wx.OK | wx.ICON_ERROR)
                finally:
                    wx.EndBusyCursor()
