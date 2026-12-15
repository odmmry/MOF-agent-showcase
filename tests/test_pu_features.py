import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

from mof_agent.pu_features import pooled_features

scripts = Path(__file__).parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("prepare_pu", scripts / "prepare_pu_benchmark.py")
prepare = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(scripts))
try:
    spec.loader.exec_module(prepare)
finally:
    sys.path.pop(0)

sys.path.insert(0, str(scripts))
try:
    import prepare_qmof_benchmark as prepare_qmof
finally:
    sys.path.pop(0)


class PuFeatureTests(unittest.TestCase):
    def test_pooled_descriptors_do_not_change_with_cell_repetition(self):
        atoms = torch.tensor([[0., 1.], [1., 0.]])
        bonds = torch.tensor([[[.1, .9]], [[.3, .7]]])
        one = ((atoms, bonds, torch.tensor([[1], [0]])), torch.tensor([0.]), "first-id")
        two = ((atoms.repeat(2, 1), bonds.repeat(2, 1, 1), torch.tensor([[1], [0], [3], [2]])),
               torch.tensor([1.]), "different-source-id")
        first, names = pooled_features(one, .2, 1.3)
        second, other_names = pooled_features(two, .2, 1.3)
        np.testing.assert_allclose(first, second, atol=1e-7)
        self.assertEqual(names, other_names)

    def test_group_constraints_are_transitive_and_order_independent(self):
        records = [dict(id="a", source="core2019", source_id="ABCDEF_clean", chemical_group="C2O"),
                   dict(id="b", source="core2019", source_id="ABCDEF01_clean", chemical_group="C3O"),
                   dict(id="c", source="hmof", source_id="hMOF-4", chemical_group="C3O")]
        other = [dict(r) for r in reversed(records)]
        prepare.freeze_groups(records)
        prepare.freeze_groups(other)
        self.assertEqual(len({r["group_id"] for r in records}), 1)
        self.assertEqual({r["id"]: r["split"] for r in records}, {r["id"]: r["split"] for r in other})

    def test_qmof_linker_sets_and_csd_families_stay_in_one_group(self):
        records = [dict(id="a", source_id="ABCDEF_FSR", declared_linkers=["C=O"]),
                   dict(id="b", source_id="ABCDEF01_FSR", declared_linkers=["C=C"]),
                   dict(id="c", source_id="hypothetical-1", declared_linkers=["C=C"]),
                   dict(id="d", source_id="unannotated", declared_linkers=[])]
        prepare_qmof.assign_groups(records)
        self.assertEqual(len({r["group_id"] for r in records[:3]}), 1)
        self.assertNotEqual(records[0]["group_id"], records[3]["group_id"])
