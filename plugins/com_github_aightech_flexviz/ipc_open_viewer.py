#!/usr/bin/env python3
"""
IPC API entrypoint: Open Fold Viewer

Launched by KiCad as a separate process via the IPC plugin system.
Reads the board as an S-expression string via IPC (no save-to-disk hack),
parses it, extracts geometry and markers, and opens the 3D viewer.
"""

import sys
import os

# Add plugin directory to path for local imports
PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)

from ipc_common import board_file_path, load_config, require, write_angles

require("kipy", "wx", "OpenGL", "numpy")

import wx
from kipy import KiCad

from geometry import extract_geometry
from kicad_parser import KiCadPCB
from markers import detect_fold_markers
from viewer import FlexViewerFrame


def main():
    kicad = KiCad()
    board = kicad.get_board()
    board_path = board_file_path(board)

    # The board comes straight from KiCad's memory, so unsaved edits are included
    pcb = KiCadPCB.parse(board.get_as_string())
    markers = detect_fold_markers(pcb, layer=load_config(board_path).marker_layer)

    app = wx.App()
    frame = FlexViewerFrame(None, extract_geometry(pcb), markers, pcb=pcb,
                            pcb_filepath=board_path, kicad_ipc=kicad,
                            write_over_ipc=lambda changes: write_angles(kicad.get_board(), changes))
    frame.Show()
    app.MainLoop()


if __name__ == "__main__":
    main()
