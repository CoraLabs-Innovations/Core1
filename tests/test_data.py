import copy
import unittest

from core1.data import grade, probes, validate


class EvaluatorTests(unittest.TestCase):
    def test_independent_known_probability_answers(self):
        by_id = {case["id"]: case for case in probes()}
        expected = {"dev-subset-1": "inconsistent", "dev-subset-2": "consistent", "dev-union-1": "inconsistent", "dev-union-2": "consistent", "dev-conditional-1": "2/5", "dev-conditional-2": "1/2", "dev-complement-1": "consistent", "dev-complement-2": "inconsistent", "dev-utility-1": "B", "dev-utility-2": "A", "dev-bayes-1": "4/13", "dev-bayes-2": "1/2"}
        self.assertEqual({key: row["expected"] for key, row in by_id.items()}, expected)

    def test_grader_cannot_pass_by_mentioning_gold_in_explanation(self):
        case = probes()[0]
        self.assertFalse(grade('{"answer":"consistent","explanation":"The other label is inconsistent."}', case)["correct"])
        self.assertFalse(grade('inconsistent', case)["format_valid"])
        self.assertFalse(grade('{"answer":"inconsistent","explanation":""}', case)["format_valid"])

    def test_equivalent_fraction_and_malformed_numeric_outputs(self):
        case = next(case for case in probes() if case["id"] == "dev-bayes-1")
        self.assertTrue(grade('{"answer":"8/26","explanation":"Bayes rule."}', case)["correct"])
        for answer in ["4/0", "NaN", "0.3", "4/13 or 1/2"]:
            self.assertFalse(grade('{"answer":"' + answer + '","explanation":"Calculation."}', case)["correct"])

    def test_family_split_leakage_is_rejected(self):
        records = copy.deepcopy(probes())
        records[1]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "leaks"):
            validate(records)

    def test_development_family_cannot_be_relabelled_as_final_test(self):
        records = copy.deepcopy(probes())
        for row in records:
            row["split"] = "test"
        with self.assertRaisesRegex(ValueError, "Development family"):
            validate(records)


if __name__ == "__main__":
    unittest.main()
