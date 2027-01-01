"""Reading the open board through KiCad's in-process (SWIG) API, KiCad 7 to 10."""

import os
import tempfile

try:
    from .kicad_parser import KiCadPCB
except ImportError:
    from kicad_parser import KiCadPCB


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
