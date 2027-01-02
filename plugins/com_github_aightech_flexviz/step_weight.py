"""Estimates what makes a STEP file large, before it is written."""

import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache

try:
    from .model_loader import load_model
    from .step_embed import size_when_embedded
    from .step_export import board_to_step_native
    from .step_models import STEP_ENDINGS, _resolve_model_path_for_step
except ImportError:
    from model_loader import load_model
    from step_embed import size_when_embedded
    from step_export import board_to_step_native
    from step_models import STEP_ENDINGS, _resolve_model_path_for_step

BYTES_PER_TRIANGLE = 650    # of a WRL model, as written by StepWriter


@dataclass
class ModelWeight:
    """What one model file adds to the STEP file."""
    path: str
    references: list    # components that use it
    size: int           # bytes, of all copies together


def model_weights(board_geometry, pcb_dir=None, pcb=None, include_wrl=False) -> list:
    """Models that an export would include, heaviest first.

    A STEP model is copied into the file once, so its size does not depend on
    how many components use it. A WRL model is written for each one.
    """
    files, weights = {}, {}
    for component in board_geometry.components:
        for model in component.models or []:
            if model.hide:
                continue
            if model.path not in files:
                files[model.path] = _resolve_model_path_for_step(model.path, pcb_dir, pcb, include_wrl)
            path = files[model.path]
            if path:
                weights.setdefault(path, ModelWeight(path, [], 0)).references.append(component.reference)
    for weight in weights.values():
        if weight.path.lower().endswith(STEP_ENDINGS):
            weight.size = _step_size(weight.path, os.stat(weight.path).st_mtime_ns)
        else:
            loaded = load_model(weight.path)
            triangles = sum(len(face) - 2 for face in loaded.mesh.faces) if loaded else 0
            weight.size = triangles * BYTES_PER_TRIANGLE * len(weight.references)
    return sorted(weights.values(), key=lambda weight: -weight.size)


@lru_cache(maxsize=1024)
def _step_size(path, _changed):
    return size_when_embedded(path)


def board_weight(board_geometry, markers, stiffeners=None) -> int:
    """Bytes that the board and its stiffeners take, or 0 when they cannot be exported."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "board.step")
        written = board_to_step_native(board_geometry, markers, path, stiffeners=stiffeners, problems=[])
        return os.path.getsize(path) if written else 0


def file_size_text(size: float) -> str:
    return f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{max(1, round(size / 1e3))} kB"
