"""Reads back a STEP file without a CAD kernel, to check what it contains."""

import re
from collections import Counter

STRING = r"'(?:[^']|'')*'"


class StepFile:
    """The entities of a STEP file, with the questions the tests ask about them."""

    def __init__(self, path):
        text = re.sub(r"/\*.*?\*/", "", open(path, encoding="utf-8").read(), flags=re.S)
        data = text[text.index("DATA;") + 5:]
        self.entities = {
            int(number): " ".join(body.split())
            for number, body in re.findall(rf"#(\d+)\s*=\s*((?:{STRING}|[^';])*);", data)}

    def of(self, kind):
        """{number: text} of the entities of one kind."""
        return {n: t for n, t in self.entities.items() if re.match(rf"{kind}\s*\(", t)}

    @staticmethod
    def references(text):
        return [int(r) for r in re.findall(r"#(\d+)", re.sub(STRING, "", text))]

    def missing_references(self):
        return {r for t in self.entities.values() for r in self.references(t)} - set(self.entities)

    def below(self, number):
        """All entities that one entity is made of."""
        found, todo = set(), [number]
        while todo:
            n = todo.pop()
            if n not in found:
                found.add(n)
                todo += self.references(self.entities[n])
        return found

    def open_edges(self):
        """Edges that do not join exactly two faces, in opposite directions."""
        wrong = []
        for shell in self.of("CLOSED_SHELL").values():
            uses = Counter()
            for face in self.references(shell):
                *bounds, _surface = self.references(self.entities[face])
                for bound in bounds:
                    flip = self.entities[bound].rstrip(")").endswith(".F.")
                    loop, = self.references(self.entities[bound])
                    for oriented in self.references(self.entities[loop]):
                        edge, = self.references(self.entities[oriented])
                        forward = self.entities[oriented].rstrip(")").endswith(".T.")
                        uses[edge, forward != flip] += 1
            wrong += [e for e, way in uses if uses[e, True] != 1 or uses[e, False] != 1]
        return wrong

    def radii(self, kind="CIRCLE"):
        return Counter(round(float(t.rstrip(")").rsplit(",", 1)[1]), 4) for t in self.of(kind).values())

    def points(self, number=None):
        numbers = self.below(number) if number else self.entities
        return [tuple(float(v) for v in re.search(r"\(([^()]*)\)\s*\)$", self.entities[n]).group(1).split(","))
                for n in numbers if self.entities[n].startswith("CARTESIAN_POINT")]

    def placed_parts(self):
        """Names of the placed parts, each with the product it refers to."""
        parts = []
        for text in self.of("NEXT_ASSEMBLY_USAGE_OCCURRENCE").values():
            name = re.findall(STRING, text)[0].strip("'")
            links = self.references(text)
            parts.append((name, self.entities[links[1]] if len(links) > 1 else None))
        return parts
