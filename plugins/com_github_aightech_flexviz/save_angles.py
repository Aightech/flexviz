"""Works out what to write on the board so that it has the angles shown in the viewer."""

import re
from dataclasses import dataclass
from typing import Optional

try:
    from .markers import FOLD_MARKER_LAYER, NAME_WITH_VALUE, angle_from_names, named_angles
except ImportError:
    from markers import FOLD_MARKER_LAYER, NAME_WITH_VALUE, angle_from_names, named_angles

SAME = 1e-6     # degrees
BOARD_CHANGED = "A fold marker is no longer on the board. Click Refresh, then save the angles again."


@dataclass
class AngleChange:
    """A new text for the dimension of a fold, or for a text such as "a=90"."""
    item_id: Optional[str]      # None for a text that has to be added
    text: str
    description: str            # for the user
    position: tuple = (0.0, 0.0)    # mm, of an added text
    layer: str = ""                 # of an added text


def angle_changes(pcb, markers, shown, shown_names, layer=FOLD_MARKER_LAYER) -> list:
    """
    Changes that give the board the angles of the viewer.

    A named angle is changed where it gets its value, so the folds keep following
    it. A fold that has another angle than its name gives gets a number instead.

    Args:
        pcb: The board as it is now
        markers: Fold markers of that board, with the angles of the board
        shown: Angle of each marker in the viewer
        shown_names: {name: angle} in the viewer
    """
    changes = []
    for name, before in named_angles(pcb, markers, layer).items():
        angle = shown_names.get(name, before)
        if abs(angle - before) > SAME:
            changes += _name_changes(pcb, markers, layer, name, before, angle)

    for i, (marker, angle) in enumerate(zip(markers, shown)):
        expected = angle_from_names(marker.angle_label, shown_names) if marker.angle_label else None
        if expected is None:
            expected = marker.angle_degrees
        if abs(angle - expected) > SAME:
            text = f"{_number(angle)}°"
            what = f"Fold {i + 1}: {marker.angle_label or _number(marker.angle_degrees) + '°'} → {text}"
            if marker.angle_label:
                what += f" (no longer follows {marker.angle_label})"
            changes.append(AngleChange(marker.item_id, text, what))
    return changes


def _name_changes(pcb, markers, layer, name, before, angle) -> list:
    changes = []
    what = f"{name}: {_number(before)}° → {_number(angle)}°"
    for item in pcb.get_layer_texts(layer):
        match = NAME_WITH_VALUE.match(item["text"])
        if match and match.group(1) == name:
            start, end = match.span(2)
            text = item["text"][:start] + _number(angle) + item["text"][end:]
            changes.append(AngleChange(item["id"], text, what))
    if not changes:
        user = next(m for m in markers if re.search(rf"\b{re.escape(name)}\b", m.angle_label))
        changes.append(AngleChange(None, f"{name}={_number(angle)}", f"{what} (new text)", user.center, layer))
    return changes


def _number(angle: float) -> str:
    """Up to six decimals, without zeros at the end."""
    text = f"{angle:.6f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text
