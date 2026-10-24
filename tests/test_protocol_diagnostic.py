import json
import unittest

from core1.prompts import PROMPTS
from core1.protocol_diagnostic import experiment_plan
from core1.runtime import ROOT


class ProtocolDiagnosticTests(unittest.TestCase):
    def test_historical_protocol_remains_frozen(self):
        plan = experiment_plan('007')

        self.assertEqual(plan['specification'].name, 'experiment-007.md')
        self.assertEqual(set(plan['prompts']), {'json', 'answer_only'})
        self.assertEqual(plan['suffix'], 'protocol-007')

    def test_experiment_017_declares_one_explanation_first_json_control(self):
        plan = experiment_plan('017')
        declaration = json.loads((ROOT / 'configs/experiment-017.json').read_text())

        self.assertEqual(plan['specification'].name, 'experiment-017.json')
        self.assertEqual(set(plan['prompts']), {'json'})
        self.assertEqual(plan['prompts']['json'], PROMPTS['explanation_first'])
        self.assertEqual(plan['suffix'], 'protocol-017')
        self.assertEqual(declaration['arms'], [{
            'name': 'json_explanation_first',
            'response_format': 'json',
            'system_prompt': 'explanation_first',
            'decoder': 'greedy',
            'seed': 17
        }])

    def test_unknown_protocol_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown retention protocol experiment'):
            experiment_plan('018')


if __name__ == '__main__':
    unittest.main()
