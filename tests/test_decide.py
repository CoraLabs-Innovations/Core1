import math
import unittest

from core1.decide import TEAMS, TOPICS, answer_set, conformal_report, conformal_threshold, fit_calibration, fit_temperature, metrics, probabilities, route_task, softmax, tasks


def records(confident, count=100):
    """Five-way records: the gold choice scores `confident` higher than the rest; every fifth is wrong."""
    rows = []
    for index in range(count):
        gold = index % 5
        top = gold if index % 5 else (gold + 1) % 5
        rows.append({'scores': [confident if choice == top else 0.0 for choice in range(5)], 'gold': gold})
    return rows


class DecideMetricTests(unittest.TestCase):
    def test_softmax_and_metrics(self):
        self.assertAlmostEqual(sum(softmax([1.0, 2.0, 3.0], 0.5)), 1.0)
        perfect = metrics([{'scores': [50.0, 0, 0, 0, 0], 'gold': 0}] * 10)
        self.assertEqual(perfect['accuracy'], 1.0)
        self.assertLess(perfect['ece'], 1e-6)
        self.assertLess(perfect['brier'], 1e-6)
        uniform = metrics([{'scores': [0.0] * 5, 'gold': 2}] * 10)
        self.assertAlmostEqual(uniform['nll'], math.log(5))

    def test_temperature_repairs_overconfidence(self):
        overconfident = records(20.0)
        self.assertGreater(metrics(overconfident)['ece'], 0.15)
        temperature = fit_temperature(overconfident)
        self.assertGreater(temperature, 1.0)
        self.assertLess(metrics(overconfident, temperature)['ece'], metrics(overconfident)['ece'])

    def test_conformal_sets_reach_target_coverage(self):
        calibration, test = records(3.0, 200), records(3.0, 200)
        threshold = conformal_threshold(calibration, 1.0, 0.1)
        report = conformal_report(test, 1.0, threshold)
        self.assertGreaterEqual(report['coverage'], 0.9)
        self.assertGreater(report['mean_set_size'], 1.0)
        self.assertEqual(answer_set({'scores': [5.0, 0, 0, 0, 0]}, 1.0, 0.5), [0])
        self.assertEqual(len(answer_set({'scores': [0.0] * 5}, 1.0, 0.1)), 5)
        # Never empty: an unreachable threshold still returns the top choice.
        self.assertEqual(answer_set({'scores': [1.0, 3.0, 0, 0, 0]}, 1.0, 1.01), [1])

    def test_length_bias_removes_token_count_penalty(self):
        # Gold answers are longer and lose about 2 nats per extra token; a fitted bias should restore them.
        rows = [{'scores': [-2.0 * 3 + 1.0, -2.0 * 1, -2.0 * 1, -2.0 * 1, -2.0 * 1], 'lengths': [3, 1, 1, 1, 1], 'gold': 0}] * 40
        self.assertEqual(metrics(rows)['accuracy'], 0.0)
        fitted = fit_calibration(rows)
        self.assertGreater(fitted['length_bias'], 1.5)
        self.assertEqual(metrics(rows, fitted)['accuracy'], 1.0)
        self.assertAlmostEqual(sum(probabilities(rows[0], fitted)), 1.0)

    def test_prior_keeps_error_free_calibration_from_collapsing(self):
        perfect = [{'scores': [2.0, 0, 0, 0, 0], 'gold': 0}] * 30
        self.assertAlmostEqual(fit_temperature(perfect), 0.25)
        self.assertGreater(fit_calibration(perfect)['temperature'], 0.25)


class DecideDataTests(unittest.TestCase):
    def test_route_splits_hold_out_tickets(self):
        splits = route_task(7)
        self.assertEqual(splits, route_task(7))
        self.assertEqual({part: len(rows) for part, rows in splits.items()}, {'train': 45, 'calibration': 20, 'test': 35})
        prompts = [row['prompt'] for rows in splits.values() for row in rows]
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertTrue(all(len(issues) == 20 and len(set(issues)) == 20 for issues in TOPICS.values()))
        self.assertEqual({row['answer'] for row in splits['test']}, set(TEAMS))

    def test_all_tasks_have_disjoint_calibration_and_test(self):
        for name, splits in tasks(7).items():
            self.assertTrue(splits['train'] and splits['calibration'] and splits['test'], name)
            seen = [row['prompt'] for row in splits['train'] + splits['calibration']]
            self.assertFalse(set(seen) & {row['prompt'] for row in splits['test']}, name)
            self.assertFalse({row['prompt'] for row in splits['train']} & {row['prompt'] for row in splits['calibration']}, name)


if __name__ == '__main__':
    unittest.main()
