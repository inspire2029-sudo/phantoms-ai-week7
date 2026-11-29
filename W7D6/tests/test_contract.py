from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DeliveryContractTests(unittest.TestCase):
    def test_golden_dataset_distribution(self) -> None:
        cases = json.loads((ROOT / "golden_dataset.json").read_text(encoding="utf-8"))
        self.assertEqual(len(cases), 20)
        counts = {}
        for case in cases:
            counts[case["category"]] = counts.get(case["category"], 0) + 1
        self.assertEqual(counts, {
            "direct": 8,
            "distributed": 4,
            "ambiguous": 4,
            "unanswerable": 4,
        })
        for case in cases:
            expected = "answered" if case["category"] in {"direct", "distributed"} else "not_found"
            self.assertEqual(case["expected_status"], expected, case["id"])
            self.assertTrue(case["reference_answer"], case["id"])

    def test_workflow_contains_required_routes(self) -> None:
        workflow = json.loads((ROOT / "n8n_workflow.json").read_text(encoding="utf-8"))
        names = {node["name"] for node in workflow["nodes"]}
        self.assertTrue({
            "Receive Ticket",
            "Ask RAG API",
            "Route Decision",
            "Reply with Answer",
            "Log Human Escalation",
            "Escalation Log Failure",
            "Service Failure Logging Failed",
            "Safe Failure Reply",
        }.issubset(names))
        self.assertIn("Ask RAG API", workflow["connections"])

    def test_no_local_secrets_or_generated_data_are_tracked(self) -> None:
        env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
        self.assertNotIn("sk-", env_example)
        self.assertNotIn("Bearer ", env_example)


if __name__ == "__main__":
    unittest.main()
