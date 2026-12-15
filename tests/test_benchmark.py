import importlib.util
import unittest
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("benchmark", Path(__file__).resolve().parents[1] / "scripts/benchmark_thermal.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class SplitContractTests(unittest.TestCase):
    def fixtures(self):
        def frame(names, values):
            return pd.DataFrame({"CoRE_name": names, "x": values, "T": [300.] * len(names)})
        return {
            "train": frame(["AAAAAA_clean", "BBBBBB_clean"], [1., 2.]),
            "val": frame(["CCCCCC_clean", "DDDDDD_clean", "EEEEEE_clean", "FFFFFF_clean",
                          "AAAAAA01_clean", "VVVVVV_clean"], [3., 4., 5., 6., 7., 1.]),
            "test": frame(["AAAAAA02_clean", "GGGGGG_clean", "CCCCCC01_clean", "HHHHHH_clean"],
                           [8., 1., 9., 10.]),
        }

    def test_known_family_and_feature_duplicates_are_removed(self):
        split = benchmark.split_manifest(self.fixtures(), ["x"], {"seed": 42, "selection_fraction_of_clean_validation": .7})
        self.assertEqual(split["primary_test"], ["HHHHHH_clean"])
        self.assertEqual(set(split["excluded_validation"]), {"AAAAAA01_clean", "VVVVVV_clean"})
        self.assertFalse(set(split["selection"]) & set(split["calibration"]))
        self.assertEqual(len(split["selection"]) + len(split["calibration"]), 4)

    def test_partitions_do_not_depend_on_target_values(self):
        data = self.fixtures()
        config = {"seed": 42, "selection_fraction_of_clean_validation": .7}
        before = benchmark.split_manifest(data, ["x"], config)
        for frame in data.values():
            frame["T"] = range(len(frame))
        self.assertEqual(before, benchmark.split_manifest(data, ["x"], config))


if __name__ == "__main__":
    unittest.main()
