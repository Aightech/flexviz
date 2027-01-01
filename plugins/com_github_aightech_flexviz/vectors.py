"""Small 3D vector helpers on plain tuples."""

import math


def _round_pt(vals, dp=6):
    """Round a tuple of floats for dedup."""
    return tuple(round(v, dp) for v in vals)


def _normalize(v):
    """Normalize a 3-vector, return tuple."""
    length = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if length < 1e-15:
        return (0.0, 0.0, 1.0)
    return (v[0] / length, v[1] / length, v[2] / length)


def _cross(a, b):
    return (
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0],
    )


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def _sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])


def _add(a, b):
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])


def _scale(v, s):
    return (v[0]*s, v[1]*s, v[2]*s)
