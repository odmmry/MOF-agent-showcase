import unittest

import numpy as np
from pymatgen.core import Lattice, Structure

from mof_agent.cif_native import native_cif_text


class NativeCifCompatibilityTests(unittest.TestCase):
    def test_loop_tags_are_unindented_without_changing_cell_or_coordinates(self):
        source = Structure(Lattice.cubic(10.), ["Zn", "C"], [[.1234567890123, .25, .375], [.5, .5, .5]])
        content = native_cif_text(source)
        self.assertIn("\n_atom_site_type_symbol\n", content)
        self.assertNotIn("\n _atom_site_", content)
        atom_rows = [line for line in content.splitlines() if line.startswith(("Zn ", "C "))]
        self.assertEqual(len(atom_rows), len(source))
        self.assertTrue(all(len(row.split()) == 6 for row in atom_rows))
        restored = Structure.from_str(content, fmt="cif")
        self.assertEqual(restored.composition, source.composition)
        np.testing.assert_allclose(restored.frac_coords, source.frac_coords, atol=1e-12, rtol=0)
        np.testing.assert_allclose(restored.lattice.matrix, source.lattice.matrix, atol=1e-12, rtol=0)
