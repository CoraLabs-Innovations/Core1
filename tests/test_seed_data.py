import copy
import json
import unittest

from core1.seed_data import approved_rows, candidates, content_hash, training_sample, validate_candidates


class SeedTests(unittest.TestCase):
    def test_thirty_original_candidates_have_valid_evidence(self):
        rows = candidates()
        self.assertEqual(len(rows), 30)
        self.assertEqual({category: sum(row["category"] == category for row in rows) for category in ("probability", "argument", "execution")}, {"probability": 10, "argument": 10, "execution": 10})
        self.assertEqual(len(validate_candidates(rows)), 30)
        self.assertEqual([row["target_response"]["answer"] for row in rows[:10]], ["1/5", "2/3", "1/2", "3/4", "5/8", "1/4", "2/5", "1/8", "1/3", "1/10"])
        self.assertEqual([row["target_response"]["answer"] for row in rows[10:20]], ["entailed"] * 5 + ["undetermined"] * 3 + ["contradicted"] * 2)

    def test_bad_gold_label_and_family_leakage_are_rejected(self):
        rows = candidates()
        rows[0]["target_response"]["answer"] = "1/2"
        with self.assertRaisesRegex(ValueError, "Target mismatch"):
            validate_candidates(rows)
        rows = candidates()
        rows[0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "split mismatch"):
            validate_candidates(rows)

    def test_pending_stale_and_revoked_approvals_do_not_export(self):
        row = candidates()[0]
        ledger = {"reviews": []}
        self.assertEqual(approved_rows([row], ledger), [])
        review = {"id": row["id"], "record_sha256": content_hash(row), "reviewer": "Unit test human placeholder", "decision": "accept", "note": "Test only; never persisted"}
        ledger["reviews"].append(review)
        self.assertEqual(approved_rows([row], ledger), [row])
        edited = copy.deepcopy(row)
        edited["target_response"]["explanation"] += " Edited."
        self.assertEqual(approved_rows([edited], ledger), [])
        ledger["reviews"].append({**review, "decision": "reject"})
        self.assertEqual(approved_rows([row], ledger), [])

    def test_completion_report_follows_actual_verification_tool_result(self):
        row = next(row for row in candidates() if row["id"] == "seed-execution-01")
        messages = training_sample(row)["messages"]
        self.assertEqual(messages[-2]["role"], "tool")
        self.assertEqual(messages[-2]["name"], "verify")
        self.assertTrue(json.loads(messages[-2]["content"])["goal_complete"])
        self.assertEqual(json.loads(messages[-1]["content"])["answer"], "repair_verified")
        row = next(row for row in candidates() if row["id"] == "seed-execution-06")
        messages = training_sample(row)["messages"]
        self.assertFalse(json.loads(messages[-2]["content"])["goal_complete"])
        self.assertEqual(json.loads(messages[-1]["content"])["answer"], "requires_approval")
