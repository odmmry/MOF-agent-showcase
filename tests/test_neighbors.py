import unittest

from mof_agent.neighbors import stable_neighbors


class Neighbor:
    def __init__(self, distance, index, image=(0, 0, 0)):
        self.distance, self.index, self.image = distance, index, image

    def __getitem__(self, item):
        return {1: self.distance, 2: self.index}[item]


class StableNeighborTests(unittest.TestCase):
    def test_tied_cutoff_selection_is_independent_of_enumeration(self):
        rows = [Neighbor(2. + (i % 2) * 1e-11, i) for i in range(20)]
        forward = [x.index for x in stable_neighbors(rows)[:12]]
        backward = [x.index for x in stable_neighbors(list(reversed(rows)))[:12]]
        self.assertEqual(forward, list(range(12)))
        self.assertEqual(forward, backward)

    def test_distances_are_preserved_and_periodic_images_break_remaining_ties(self):
        a, b = Neighbor(2.00000000001, 1, (1, 0, 0)), Neighbor(2., 1, (-1, 0, 0))
        self.assertEqual(stable_neighbors([a, b]), [b, a])
        self.assertEqual(a.distance, 2.00000000001)
