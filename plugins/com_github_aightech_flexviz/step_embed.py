"""Copies a whole STEP file into the file being written."""

import re

_STRING = r"'(?:[^']|'')*'"
_COMMENT_OR_STRING = re.compile(rf"/\*.*?\*/|({_STRING})", re.DOTALL)
_ENTITY = re.compile(rf"#(\d+)\s*=\s*((?:{_STRING}|[^';])*);")
_REFERENCE = re.compile(rf"{_STRING}|#(\d+)")
_ITEMS = re.compile(rf"(REPRESENTATION\s*\(\s*{_STRING}\s*,\s*\()\s*(\)?)")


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
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as file:
                text = file.read()
        except OSError:
            return []
        text = _COMMENT_OR_STRING.sub(lambda m: m.group(1) or " ", text)
        start = re.search(r"\bDATA\s*(\([^;]*\))?\s*;", text)
        entities = {int(n): body for n, body in _ENTITY.findall(text, start.end())} if start else {}
        roots = _top_level_products(entities)
        if not roots:
            return []

        placement = self._placement((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
        shapes = {shape for _, shape in roots}
        for shape in shapes:
            entities[shape] = _ITEMS.sub(
                lambda m: f"{m.group(1)}#-1{')' if m.group(2) else ','}", entities[shape], count=1)
        numbers = {old: self._next_id + i for i, old in enumerate(entities)}
        self._next_id += len(entities)

        def renumber(match):
            if match.group(1) is None:
                return match.group(0)
            return f"#{numbers[int(match.group(1))]}" if int(match.group(1)) in numbers else "$"

        for old, body in entities.items():
            body = _REFERENCE.sub(renumber, " ".join(body.split()))
            if old in shapes:
                body = body.replace("#-1", f"#{placement}", 1)
            self._entities.append((numbers[old], body.encode("ascii", "replace").decode("ascii")))
        return [(numbers[product], numbers[shape], placement) for product, shape in roots]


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
