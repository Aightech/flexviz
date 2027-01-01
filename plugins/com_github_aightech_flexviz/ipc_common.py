"""Helpers shared by the IPC API entry points (KiCad 9 and later)."""

import os
import subprocess
import sys

INSTALL_HELP = {
    "wx": ("wxPython", "sudo apt install python3-wxgtk4.0   (Debian, Ubuntu)\n"
                       "sudo dnf install python3-wxpython4  (Fedora)\n"
                       "sudo pacman -S python-wxpython      (Arch)"),
    "numpy": ("numpy", "sudo apt install python3-numpy"),
    "OpenGL": ("PyOpenGL", "pip install PyOpenGL"),
    "kipy": ("kicad-python", "pip install kicad-python"),
}


def require(*modules: str) -> None:
    """Exit with a visible explanation if any module cannot be imported.

    KiCad runs IPC plugins in the background, where a traceback goes unseen.
    """
    for module in modules:
        try:
            __import__(module)
        except ImportError as error:
            package, command = INSTALL_HELP[module]
            show_error(
                f"Flex Viewer needs {package}, which could not be loaded:\n{error}\n\n"
                f"On Linux, install it with:\n{command}\n\n"
                "Then open KiCad's Preferences > Plugins and choose "
                "'Recreate Plugin Environment'.")
            sys.exit(1)


def show_error(message: str) -> None:
    """Show an error with whatever is available: wx, tkinter, a desktop tool, stderr."""
    print(message, file=sys.stderr)
    title = "Flex Viewer"
    try:
        import wx
        app = wx.App()  # noqa: F841 - wx needs a live App to show a dialog
        wx.MessageBox(message, title, wx.OK | wx.ICON_ERROR)
        return
    except ImportError:
        pass
    try:
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk()
        root.withdraw()
        messagebox.showerror(title, message)
        root.destroy()
        return
    except Exception:  # tkinter missing, or no display
        pass
    for command in (["zenity", "--error", "--no-markup", f"--title={title}", f"--text={message}"],
                    ["kdialog", "--title", title, "--error", message],
                    ["notify-send", title, message]):
        try:
            subprocess.run(command, check=False)
            return
        except FileNotFoundError:
            continue


def board_file_path(board):
    """Full path of the open board, or None if it has never been saved.

    The board itself only knows its file name; the folder comes from the project.
    """
    document = board.document
    folder = document.project.path
    name = document.board_filename or board.name
    if not name:
        return None
    return os.path.join(folder, name) if folder else name


def load_config(board_path):
    """Per-board settings, or the defaults for an unsaved board."""
    from config import FlexConfig
    return FlexConfig.load_for_pcb(board_path) if board_path else FlexConfig()
