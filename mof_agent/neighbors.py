"""Versioned ordering for numerically tied periodic neighbors.

Only the ordering key is rounded. Physical distances and Gaussian features are
unchanged. This is a distinct graph policy, not the frozen legacy baseline.
"""

STABLE_POLICY = "distance-ties-1e-8-index-image-v1"


def stable_neighbors(neighbors):
    def key(neighbor):
        image = getattr(neighbor, "image", (0, 0, 0))
        return (round(float(neighbor[1]), 8), int(neighbor[2]), tuple(int(x) for x in image))
    return sorted(neighbors, key=key)
