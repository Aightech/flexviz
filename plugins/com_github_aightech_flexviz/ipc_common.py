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


def write_angles(board, changes) -> None:
    """
    Give fold markers of the open board new texts, as one undo step.

    Raises:
        ValueError: If a marker is gone. Nothing is changed then.
    """
    from kipy.board_types import BoardLayer, BoardText
    from kipy.geometry import Vector2
    from kipy.util import from_mm
    from save_angles import BOARD_CHANGED

    items = {item.id.value: item for item in [*board.get_dimensions(), *board.get_text()]}
    changed, added = [], []
    for change in changes:
        if change.item_id is None:
            text = BoardText()
            text.value = change.text
            text.position = Vector2.from_xy(*(from_mm(v) for v in change.position))
            text.layer = getattr(BoardLayer, "BL_" + change.layer.replace(".", "_"))
            # The API applies no defaults
            text.attributes.size = Vector2.from_xy(from_mm(1.5), from_mm(1.5))
            text.attributes.stroke_width = from_mm(0.2)
            added.append(text)
            continue
        item = items.get(change.item_id)
        if item is None:
            raise ValueError(BOARD_CHANGED)
        if hasattr(item, "override_text"):
            item.override_text_enabled = True
            item.override_text = change.text
        else:
            item.value = change.text
        changed.append(item)

    commit = board.begin_commit()
    try:
        if changed:
            board.update_items(changed)
        if added:
            board.create_items(added)
        board.push_commit(commit, "Save fold angles")
    except Exception:
        board.drop_commit(commit)
        raise
