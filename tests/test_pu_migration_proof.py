"""High AUC or an edited graph label cannot waive migration deployment gates."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mof_agent.pu_features import feature_schema_hash
from mof_agent.pu_migration import gate_results, numeric_model_hash
from mof_agent.pu_reference import PuReference


class StableMigrationProofTests(unittest.TestCase):
    def report(self):
        return {"comparison": {"stable_PU": {"source_ROC_AUC": .995}, "original_baseline": {"source_ROC_AUC": .92},
                               "original_PU": {"source_ROC_AUC": .995}},
                "paired_group_AUC_gain_over_original": {"CI95": [.04, .1]},
                "coverage": {"P_domain_all_drawn": .95, "U_domain_all_drawn": .9,
                             "P_effective_selected_recall_all_drawn": .9, "common_test_fraction": 1.}}

    def test_high_auc_cannot_hide_positive_domain_abstention_or_missing_common_cases(self):
        for field, value in [("P_domain_all_drawn", .79), ("P_effective_selected_recall_all_drawn", .79),
                             ("U_domain_all_drawn", .79), ("common_test_fraction", .99)]:
            with self.subTest(field=field):
                report = self.report(); report["coverage"][field] = value
                self.assertFalse(all(g["passed"] for g in gate_results(report).values()))

    def artifact(self, root):
        # Synthetic integrity fixture only; these metrics are not material results.
        protocol = json.loads((Path(__file__).resolve().parents[1] / "configs/pu_stable_migration_v1.json").read_text())
        names = ["TEST-ONLY-feature"]
        np.savez_compressed(root / "domain.npz", mean=np.zeros(3), scale=np.ones(3), train_scaled=np.zeros((6, 3)))
        numeric = {"mean": [0., 0., 0.], "scale": [1., 1., 1.], "coef": [0., 0., 0.], "intercept": 0.}
        (root / "migration_protocol.json").write_text(json.dumps(protocol))
        report = self.report(); report["gates"] = gate_results(report)
        proof = {"protocol_sha256": hashlib.sha256((root / "migration_protocol.json").read_bytes()).hexdigest(),
                 "manifest_sha256": protocol["manifest_sha256"], "numeric_model_sha256": numeric_model_hash(numeric),
                 "domain_sha256": hashlib.sha256((root / "domain.npz").read_bytes()).hexdigest(),
                 "domain_threshold": 2., "validation_threshold": .5, "backbone_assets_sha256": "TEST-ONLY", "evaluation": report}
        (root / "migration_proof.json").write_text(json.dumps(proof))
        meta = {"schema_version": 1, "diagnostic_only": True, "experimental_probability": False,
                "graph_policy": "stable-v1", "reference_normalization": protocol["reference_normalization"],
                "base_feature_names": names, "base_feature_schema_sha256": feature_schema_hash(names),
                "model_feature_names": names + ["legacy_CLscore", "legacy_ensemble_std"], "include_legacy_features": True,
                "model_type": "logistic", "legacy_weight": 0., "legacy_feature_decimal_places": 5,
                "domain_threshold": 2., "validation_threshold": .5, "logistic": numeric,
                "backbone_assets_sha256": "TEST-ONLY", "manifest_sha256": protocol["manifest_sha256"],
                "validation_scope": "TEST-ONLY", "limitations": ["Synthetic code integrity fixture"],
                "resources_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()},
                "graph_validation": {"profile": protocol["protocol_version"], "proof_file": "migration_proof.json", "protocol_file": "migration_protocol.json"}}
        (root / "metadata.json").write_text(json.dumps(meta))
        return meta

    def test_relabeling_a_legacy_artifact_does_not_supply_a_verified_stable_proof(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); meta = self.artifact(root)
            del meta["graph_validation"]
            meta["diagnostic_only"] = False
            (root / "metadata.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "separately verified"):
                PuReference(root, allow_diagnostic=True)

    def test_model_or_domain_threshold_tampering_is_rejected_even_with_valid_resource_files(self):
        for mutation in ["model", "threshold"]:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as folder:
                root = Path(folder); meta = self.artifact(root)
                PuReference(root, allow_diagnostic=True)
                if mutation == "model":
                    meta["logistic"]["intercept"] = 100.
                else:
                    meta["domain_threshold"] = 1000.
                (root / "metadata.json").write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, "proof failed"):
                    PuReference(root, allow_diagnostic=True)

    def test_edited_pass_flags_cannot_hide_failed_numeric_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); meta = self.artifact(root)
            proof_path = root / "migration_proof.json"; proof = json.loads(proof_path.read_text())
            proof["evaluation"]["coverage"]["P_domain_all_drawn"] = .1
            proof_path.write_text(json.dumps(proof))
            meta["resources_sha256"]["migration_proof.json"] = hashlib.sha256(proof_path.read_bytes()).hexdigest()
            (root / "metadata.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "proof failed"):
                PuReference(root, allow_diagnostic=True)

    def test_staging_flag_cannot_be_promoted_without_completed_runtime_parity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); meta = self.artifact(root)
            meta["diagnostic_only"] = False
            (root / "metadata.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "completed runtime parity"):
                PuReference(root)
