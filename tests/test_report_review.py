import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.prepare_report_review import allocate
from scripts.summarize_report_review import (
    adjudication_inputs,
    read_adjudication,
    read_sheet,
    review_assignments,
    summarize,
    write_adjudication,
)


class PairedReviewTests(unittest.TestCase):
    def test_adjudication_binds_answers_and_preserves_shared_evidence_errors(self):
        # Test-only inputs. These labels are not participant responses.
        candidates = [{"id": f"c{i}", "structure": {"cif_sha256": f"{i:064x}"}} for i in range(21)]
        allocations = allocate(candidates)
        target = allocations[0][0]["id"]
        durations = {"models": 30, "evidence": 20, "explanation": 15}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            key_path = root / "coordinator.json"
            key = {"assignments": [], "explanation_unavailable": []}
            response_paths = []
            responses = {}
            for reviewer in (1, 2):
                name = f"R{reviewer}"
                response_path = root / f"{name}-test.md"
                response_paths.append(response_path)
                sheets = []
                cards = []
                for i, allocation in enumerate(allocations, 1):
                    candidate, method = allocation[0], allocation[reviewer]
                    code = f"{name}-{i:02d}"
                    key["assignments"].append(dict(code=code, method=method, candidate=candidate["id"],
                        cif_sha256=candidate["structure"]["cif_sha256"], interval_answer="跨目标"))
                    cards.append(f"## {code}\n\n虚构卡片内容 {code}")
                    sheets.append(f"| {code} | 跨目标 | 先核查 | 测试理由 | 测试依据 | {durations[method]} |")
                (root / f"{name}.md").write_text("\n\n".join(cards) + "\n", encoding="utf-8")
                response_path.write_text("\n".join(sheets) + "\n", encoding="utf-8")
                responses.update(read_sheet(response_path, name))
            key_path.write_text(json.dumps(key), encoding="utf-8")
            assignments = review_assignments(key, responses)
            cards, stamp = adjudication_inputs(key_path, response_paths, responses)
            form = root / "adjudication.md"
            write_adjudication(form, stamp, cards, responses)
            template = form.read_text(encoding="utf-8")
            self.assertNotIn("explanation", template)
            self.assertNotIn(target + "\n", template)
            with self.assertRaisesRegex(ValueError, "unknown verdict"):
                read_adjudication(form, stamp, cards, responses)
            completed = template
            for code, assignment in assignments.items():
                verdict, flag = ("依据不支持", "错挂温度") if assignment["candidate"] == target else ("依据支持", "无")
                completed = completed.replace(f"| {code} | | | |", f"| {code} | {verdict} | {flag} | 测试说明 |")
            form.write_text(completed, encoding="utf-8")
            report = summarize(key, assignments, responses, read_adjudication(form, stamp, cards, responses))
            self.assertFalse(report["disagreements"])
            self.assertEqual(len(report["review_findings"]), 2)
            self.assertEqual({row["candidate"] for row in report["review_findings"]}, {target})
            self.assertEqual({row["count"] for row in report["paired_descriptive"]}, {7})
            for row in report["paired_descriptive"]:
                self.assertEqual(row["median_seconds_right_minus_left"], durations[row["right"]] - durations[row["left"]])
            self.assertEqual({group["count"] for group in report["results"].values()}, {14})

            form.write_text(completed.replace("虚构卡片内容 R1-01", "改写的卡片"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "were changed"):
                read_adjudication(form, stamp, cards, responses)
            form.write_text(completed, encoding="utf-8")
            response_paths[0].write_text(response_paths[0].read_text(encoding="utf-8").replace("测试理由", "另一个答卷"),
                                         encoding="utf-8")
            new_responses = {**read_sheet(response_paths[0], "R1"), **read_sheet(response_paths[1], "R2")}
            _, new_stamp = adjudication_inputs(key_path, response_paths, new_responses)
            with self.assertRaisesRegex(ValueError, "input digest differs"):
                read_adjudication(form, new_stamp, cards, new_responses)


if __name__ == "__main__":
    unittest.main()
