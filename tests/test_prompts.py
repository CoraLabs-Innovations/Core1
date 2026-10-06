import unittest

from core1.data import grade, probes
from core1.prompts import PLAIN, PROMPTS


class PromptTests(unittest.TestCase):
    def test_order_is_the_only_prompt_control_difference(self):
        self.assertEqual(PROMPTS["answer_first"], PLAIN + ' Put the "answer" field first, followed by "explanation".')
        self.assertEqual(PROMPTS["explanation_first"], PLAIN + ' Put the "explanation" field first, followed by "answer".')

    def test_grading_does_not_depend_on_json_field_order(self):
        case = probes()[0]
        answer_first = '{"answer":"inconsistent","explanation":"Subset probability cannot exceed its superset."}'
        explanation_first = '{"explanation":"Subset probability cannot exceed its superset.","answer":"inconsistent"}'
        self.assertTrue(grade(answer_first, case)["correct"])
        self.assertEqual(grade(answer_first, case), grade(explanation_first, case))
