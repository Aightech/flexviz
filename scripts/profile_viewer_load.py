#!/usr/bin/env python3
"""Measure what the viewer does for a board, without a window.

Shows where the time goes when a board is opened, and how long an angle change takes.

Usage:
    python3 scripts/profile_viewer_load.py path/to/board.kicad_pcb
"""

import argparse
import sys
import time
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent / "plugins" / "com_github_aightech_flexviz"
sys.path.insert(0, str(PLUGIN_DIR))

from config import FlexConfig  # noqa: E402
from folding import Folding, split_board  # noqa: E402
from geometry import extract_geometry  # noqa: E402
from kicad_parser import KiCadPCB  # noqa: E402
from layers import (  # noqa: E402
    build_board_layer, build_components_layer, build_pads_layer, build_stiffeners_layer, build_traces_layer,
)
from markers import detect_fold_markers  # noqa: E402
from model_layer import ModelShapes, build_models_layer  # noqa: E402
from stiffener import extract_stiffeners  # noqa: E402
from validation import validate_design  # noqa: E402


def timed(label, action):
    start = time.perf_counter()
    result = action()
    elapsed = (time.perf_counter() - start) * 1000
    print(f"  {label:<36} {elapsed:>9.1f} ms")
    return result, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pcb", type=Path)
    path = parser.parse_args().pcb
    config = FlexConfig.load_for_pcb(str(path))
    strips = max(1, config.bend_subdivisions)
    total = 0.0

    def step(label, action):
        nonlocal total
        result, elapsed = timed(label, action)
        total += elapsed
        return result

    print("Before the window opens")
    pcb = step("read the file", lambda: KiCadPCB.load(path))
    board = step("geometry", lambda: extract_geometry(pcb))
    markers = step("fold markers", lambda: detect_fold_markers(pcb, layer=config.marker_layer))
    stiffeners = step("stiffeners", lambda: extract_stiffeners(pcb, config))
    step("design checks", lambda: validate_design(markers, board, stiffeners, config))

    print("In the background")
    folding = step("split at the bends", lambda: Folding(split_board(board, markers)))
    layers = [step("board", lambda: build_board_layer(board, folding, strips))]
    print(f"  {'-> board visible after':<36} {total:>9.1f} ms")
    layers.append(step("stiffeners", lambda: build_stiffeners_layer(board, folding, stiffeners, strips)))
    layers.append(step("component boxes", lambda: build_components_layer(board, folding)))
    layers.append(step("pads", lambda: build_pads_layer(board, folding, strips)))
    layers.append(step("traces", lambda: build_traces_layer(board, folding, strips)))
    print(f"  {'-> everything but 3D models after':<36} {total:>9.1f} ms")

    print("3D models")
    def models():
        return build_models_layer(board, folding, str(path.parent), pcb, str(path), shapes=ModelShapes())
    model_layer, _ = timed("first time", models)
    timed("again, from the disk cache", models)

    print("Angle change")
    if markers:
        markers[0].angle_degrees += 1
    timed("new place of every region", folding.update)
    timed("all corners (only needed for export)", lambda: [layer.world(folding) for layer in layers])

    triangles = sum(layer.triangle_count for layer in layers)
    print(f"\n{len(markers)} folds, {len(folding.groups)} groups of regions, {triangles} triangles, "
          f"and {model_layer.triangle_count} in {len(model_layer.placements)} 3D models")


if __name__ == "__main__":
    main()
