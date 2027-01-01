"""Writes models like KiCad's cache has them, for the tests."""

import struct

from kicad_models import cache_name


def point(*xyz):
    return struct.pack("<3d", *xyz)


def transform(name, move=(0, 0, 0), axis=(0, 0, 1), turn=0.0, scale=(1, 1, 1), children=(), shapes=()):
    return (b"[TXFM_%d]" % name + point(0, 0, 0) + point(*move) + point(*axis) + struct.pack("<d", turn)
            + point(*scale) + point(0, 0, 0) + struct.pack("<d", 0)
            + struct.pack("<4Q", len(children), 0, len(shapes), 0) + b"".join(children) + b"".join(shapes))


def appearance(name, rgb):
    return b"[APP_%d]" % name + struct.pack("<14f", 0, 0, 0, 0, 0, *rgb, 0, 0, 0, 0, 0, 0)


def shape(name, look, own_look=True, normals=True):
    corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    faces = (b"[FACE_%d]" % name + bytes([1, 0, 1, int(normals), 0, 0, 0])
             + b"[COORD_%d]" % name + struct.pack("<Q", 3) + b"".join(point(*c) for c in corners)
             + b"[COORDIDX_%d]" % name + struct.pack("<Q3i", 3, 0, 1, 2))
    if normals:
        faces += b"[NORM_%d]" % name + struct.pack("<Q", 3) + point(0, 0, 1) * 3
    return b"[SHAPE_%d]" % name + bytes([int(own_look), int(not own_look), 1, 0]) + look + faces


HEADER = b"(VERSION:2)(PLUGIN_3D_OCE:1.4.2.0)"


def add_model(folder, kicad_cache, name="part.step", rgb=(1, 0, 0)):
    path = folder / name
    path.write_bytes(b"ISO-10303-21; " + name.encode())
    converted = HEADER + transform(1, shapes=[shape(1, appearance(1, rgb))])
    (kicad_cache / "3d" / (cache_name(path.read_bytes()) + ".3dc")).write_bytes(converted)
    return str(path)
