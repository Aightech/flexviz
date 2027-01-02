"""Recipe and normal of a board region, for the OCP exporter."""

try:
    from .vectors import _normalize, _sub, _scale, _dot
    from .bend_transform import compute_normal, recipe_from_region
except ImportError:
    from vectors import _normalize, _sub, _scale, _dot
    from bend_transform import compute_normal, recipe_from_region


def _recipe_with_fold_defs(recipe):
    """Convert a region fold_recipe to use FoldDefinitions. Delegates to bend_transform.recipe_from_region."""
    # Create a minimal object with fold_recipe attribute for the canonical function
    class _Holder:
        fold_recipe = recipe
    return recipe_from_region(_Holder())


def _compute_region_normal(region, recipe):
    """Compute the surface normal for a region."""
    if region.representative_point:
        return compute_normal(region.representative_point, recipe)
    # Fallback: use centroid
    if region.outline:
        n = len(region.outline)
        cx = sum(p[0] for p in region.outline) / n
        cy = sum(p[1] for p in region.outline) / n
        return compute_normal((cx, cy), recipe)
    return (0.0, 0.0, 1.0)


def _is_bend_region(recipe):
    """Check if the last entry in the recipe is IN_ZONE (bend region)."""
    if not recipe:
        return False
    last_entry = recipe[-1]
    return last_entry[1] == "IN_ZONE"


def _snap_to_plane(vertices_3d, normal):
    """Snap 3D vertices to a best-fit plane to eliminate floating-point drift.

    Uses the centroid and normal to define the plane, then projects all points onto it.
    """
    if not vertices_3d or len(vertices_3d) < 3:
        return vertices_3d

    n = _normalize(normal)
    # Compute centroid
    count = len(vertices_3d)
    cx = sum(v[0] for v in vertices_3d) / count
    cy = sum(v[1] for v in vertices_3d) / count
    cz = sum(v[2] for v in vertices_3d) / count
    center = (cx, cy, cz)

    # Project each vertex onto the plane defined by (center, n)
    result = []
    for v in vertices_3d:
        diff = _sub(v, center)
        dist = _dot(diff, n)
        projected = _sub(v, _scale(n, dist))
        result.append(projected)
    return result
