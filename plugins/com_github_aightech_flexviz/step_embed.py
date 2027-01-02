"""Copies a whole STEP file into the file being written."""

import re

_STRING = r"'(?:[^']|'')*'"
_COMMENT_OR_STRING = re.compile(rf"/\*.*?\*/|({_STRING})", re.DOTALL)
_ENTITY = re.compile(rf"#(\d+)\s*=\s*((?:{_STRING}|[^';])*);")
_REFERENCE = re.compile(rf"{_STRING}|#(\d+)")
_ITEMS = re.compile(rf"(REPRESENTATION\s*\(\s*{_STRING}\s*,\s*\()\s*(\)?)")

# Entries that only describe a place, a shape or a look. Equal ones can be shared.
# Each group only refers to the groups before it. Corners, edges and faces are not
# here: two of them at the same place are still two.
_SHARED = [re.compile(rf"(?:{kinds})\s*\(") for kinds in (
    r"\(\s*(?:NAMED|LENGTH|PLANE_ANGLE|SOLID_ANGLE)_UNIT|CARTESIAN_POINT|DIRECTION|COLOUR_RGB|DRAUGHTING_PRE_DEFINED_(?:COLOUR|CURVE_FONT)",
    "UNCERTAINTY_MEASURE_WITH_UNIT|VECTOR|AXIS[12]_PLACEMENT(?:_[23]D)?|FILL_AREA_STYLE_COLOUR|CURVE_STYLE",
    "LINE|CIRCLE|ELLIPSE|PLANE|(?:CYLINDRICAL|CONICAL|SPHERICAL|TOROIDAL)_SURFACE|B_SPLINE_CURVE_WITH_KNOTS|FILL_AREA_STYLE",
    "B_SPLINE_SURFACE_WITH_KNOTS|SURFACE_OF_(?:LINEAR_EXTRUSION|REVOLUTION)|SURFACE_STYLE_FILL_AREA",
    "SURFACE_SIDE_STYLE",
    "SURFACE_STYLE_USAGE",
    "PRESENTATION_STYLE_ASSIGNMENT",
)]


class StepEmbedder:
    """File-embedding part of StepWriter."""

    def embed_step_file(self, path: str) -> list:
        """
        Copy everything in a STEP file, and return its top-level products.

        The file keeps its own units, colours and sub-assemblies, because all
        entities are copied. Only their numbers change.

        Returns:
            (product definition, shape, placement) for each top-level product, for
            `add_part`. Empty when the file has no shapes that can be placed.
        """
        entities = _read_entities(path)
        roots = _top_level_products(entities)
        if not roots:
            return []

        same = _merge_repeated(entities)
        placement = self._placement((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
        shapes = {shape for _, shape in roots}
        for shape in shapes:
            entities[shape] = _ITEMS.sub(
                lambda m: f"{m.group(1)}#-1{')' if m.group(2) else ','}", entities[shape], count=1)
        numbers = {old: self._next_id + i for i, old in enumerate(entities)}
        self._next_id += len(entities)
        numbers.update((old, numbers[kept]) for old, kept in same.items())

        def renumber(match):
            if match.group(1) is None:
                return match.group(0)
            return f"#{numbers[int(match.group(1))]}" if int(match.group(1)) in numbers else "$"

        for old, body in entities.items():
            body = _REFERENCE.sub(renumber, body)
            if old in shapes:
                body = body.replace("#-1", f"#{placement}", 1)
            self._entities.append((numbers[old], body.encode("ascii", "replace").decode("ascii")))
        return [(numbers[product], numbers[shape], placement) for product, shape in roots]


def size_when_embedded(path: str) -> int:
    """Bytes that `embed_step_file` adds to the file, about."""
    entities = _read_entities(path)
    _merge_repeated(entities)
    # Numbers are longer in a large file: 11 is for "#1234567=" and the line end
    return sum(len(body) + 11 + body.count("#") for body in entities.values())


def _read_entities(path: str) -> dict:
    """{number: text} of everything in a STEP file, without comments and line breaks."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as file:
            text = file.read()
    except OSError:
        return {}
    text = _COMMENT_OR_STRING.sub(lambda m: m.group(1) or " ", text)
    start = re.search(r"\bDATA\s*(\([^;]*\))?\s*;", text)
    if not start:
        return {}
    return {int(number): " ".join(body.split()) for number, body in _ENTITY.findall(text, start.end())}


def _merge_repeated(entities) -> dict:
    """
    Remove entries that say the same as an earlier one.

    Some programs write every point and direction again for each use, which
    makes a file twice as large.

    Returns:
        {number of a removed entry: number of the equal one that is kept}
    """
    groups = [[] for _ in _SHARED]
    for number, body in entities.items():
        for group, kinds in zip(groups, _SHARED):
            if kinds.match(body):
                group.append(number)
                break

    same: dict = {}

    def kept(match):
        number = match.group(1)
        return f"#{same.get(int(number), number)}" if number else match.group(0)

    for group in groups:
        first: dict = {}
        for number in group:
            body = entities[number] = _REFERENCE.sub(kept, entities[number])
            if first.setdefault(body, number) != number:
                same[number] = first[body]
                del entities[number]
    return same


def _top_level_products(entities) -> list:
    """(product definition, shape) of the products that are not part of another one."""
    def references(text):
        return [int(n) for n in _REFERENCE.findall(text) if n]

    def of(kind):
        return [references(text) for text in entities.values() if re.match(rf"{kind}\s*\(", text)]

    used = {links[1] for links in of("NEXT_ASSEMBLY_USAGE_OCCURRENCE") if len(links) > 1}
    found = {}
    for links in of("SHAPE_DEFINITION_REPRESENTATION"):
        if len(links) != 2 or not all(n in entities for n in links):
            continue
        product = (references(entities[links[0]]) or [None])[-1]
        is_product = re.match(r"PRODUCT_DEFINITION(_WITH_ASSOCIATED_DOCUMENTS)?\s*\(", entities.get(product, ""))
        if is_product and product not in used and _ITEMS.search(entities[links[1]]):
            found.setdefault(product, links[1])
    return list(found.items())
