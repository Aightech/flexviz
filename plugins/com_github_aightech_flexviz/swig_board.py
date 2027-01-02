"""Reading and changing the open board through KiCad's in-process (SWIG) API, KiCad 7 to 10."""

import os
import tempfile

try:
    from .kicad_parser import KiCadPCB
    from .save_angles import BOARD_CHANGED
except ImportError:
    from kicad_parser import KiCadPCB
    from save_angles import BOARD_CHANGED

VIEWER_ACTION = "Open Fold Viewer"  # name of the button, also in KiCad's menu
_waiting: list = []     # a change for run_waiting_change()


def read_open_board(pcbnew, board_path: str) -> KiCadPCB:
    """
    Parse the board open in KiCad, including edits that are not saved yet.

    The board is written to a temporary file, so the user's own file is never
    touched.

    Args:
        pcbnew: KiCad's ``pcbnew`` module
        board_path: The board's own file, read if no snapshot can be made
    """
    board = pcbnew.GetBoard()
    if board is not None:
        with tempfile.TemporaryDirectory(prefix="flexviz_") as folder:
            snapshot = os.path.join(folder, "board.kicad_pcb")
            skip_settings = True  # do not write a project file as well
            if pcbnew.SaveBoard(snapshot, board, skip_settings) and os.path.exists(snapshot):
                return KiCadPCB.load(snapshot)
    return KiCadPCB.load(board_path)


def write_angles(pcbnew, board, changes) -> None:
    """
    Give fold markers of the open board new texts.

    Raises:
        ValueError: If a marker is gone. Nothing is changed then.
    """
    items = {item.m_Uuid.AsString(): item for item in board.GetDrawings()}
    if any(change.item_id is not None and change.item_id not in items for change in changes):
        raise ValueError(BOARD_CHANGED)
    for change in changes:
        if change.item_id is None:
            text = pcbnew.PCB_TEXT(board)
            text.SetText(change.text)
            text.SetPosition(pcbnew.VECTOR2I(*(pcbnew.FromMM(v) for v in change.position)))
            text.SetLayer(board.GetLayerID(change.layer))
            board.Add(text)
            continue
        item = items[change.item_id]
        if hasattr(item, "SetOverrideText"):
            item.SetOverrideTextEnabled(True)
            item.SetOverrideText(change.text)
            item.Update()
        else:
            item.SetText(change.text)


def change_open_board(change) -> None:
    """
    Run change() so that KiCad can undo it and asks to save the board.

    KiCad only notices changes that are made while one of its plugin buttons
    runs. The viewer is open long after that, so this presses the button again,
    and the button calls run_waiting_change(). Without the button the change is
    made all the same, but KiCad does not know about it until the board is saved.
    """
    errors = []

    def careful():
        try:
            change()
        except Exception as error:
            errors.append(error)

    _waiting.append(careful)
    _press_viewer_button()
    run_waiting_change()  # if the button did not
    if errors:
        raise errors[0]


def run_waiting_change() -> bool:
    """Make the change that change_open_board() asked for. Returns whether there was one."""
    if not _waiting:
        return False
    _waiting.pop()()
    return True


def _press_viewer_button() -> None:
    import wx

    def items(menu):
        for item in menu.GetMenuItems():
            if item.GetSubMenu():
                yield from items(item.GetSubMenu())
            else:
                yield item

    for window in wx.GetTopLevelWindows():
        bar = window.GetMenuBar() if isinstance(window, wx.Frame) else None
        for menu, _title in bar.GetMenus() if bar else []:
            for item in items(menu):
                if item.GetItemLabelText() == VIEWER_ACTION:
                    window.ProcessEvent(wx.CommandEvent(wx.wxEVT_MENU, item.GetId()))
                    return
