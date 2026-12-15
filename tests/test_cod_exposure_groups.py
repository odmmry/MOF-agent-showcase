import unittest

from scripts.audit_cod_exposure_groups import group_accessions


class CodExposureGroupTests(unittest.TestCase):
    def test_paper_links_connect_candidates_to_frozen_history_transitively(self):
        no_matches = dict(bytes=[], normalized_cif=[], nonmetal_composition=[], full_composition=[])
        variants = [
            dict(cod_id="1000001", doi="10.1234/a", matches=no_matches),
            dict(cod_id="1000002", doi="10.1234/a", matches=dict(no_matches, full_composition=["old-a"])),
            dict(cod_id="1000003", doi="10.1234/b", matches=dict(no_matches, nonmetal_composition=["old-b"])),
            dict(cod_id="1000004", doi="10.1234/c", matches=no_matches),
        ]
        history = {"old-a": {"group_id": "history-1"}, "old-b": {"group_id": "history-1"}}
        groups = group_accessions(variants, history)
        self.assertEqual(groups, [
            dict(cod_ids=["1000001", "1000002", "1000003"], DOIs=["10.1234/a", "10.1234/b"], exposure_groups=["history-1"]),
            dict(cod_ids=["1000004"], DOIs=["10.1234/c"], exposure_groups=[]),
        ])
