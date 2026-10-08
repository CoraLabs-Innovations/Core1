import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core1.evaluation import paired, summarize
from core1.evaluation_data import cases
from core1.readiness import retention_readiness
from core1.responses import grade_generation, strict_json
from core1.runtime import GIB, save, sha256
from core1.seed_data import load_candidates
from core1.supervisor import monitor
from core1.supervision import render_example, validate_spans
from core1.trajectory import BINDING_FIELDS, binding, train as train_trajectory, update_order
from core1.training import verify_resume_state


class TranscriptTokenizer:
    """Character tokenizer with independent, explicit message boundaries."""
    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        text = ''.join(f'<{message["role"]}>' + message['content'] + '<end>' for message in messages)
        if add_generation_prompt:
            text += '<assistant>'
        return list(map(ord, text))


class ReviewFixTests(unittest.TestCase):
    def test_supervision_includes_calls_and_final_but_excludes_tool_results(self):
        messages = [{'role': 'system', 'content': 'RULES'}, {'role': 'user', 'content': 'TASK'},
                    {'role': 'assistant', 'content': 'CALL', 'tool_calls': [{'name': 'verify'}]},
                    {'role': 'tool', 'content': 'TOOL-RESULT-MUST-NOT-BE-LEARNED'},
                    {'role': 'assistant', 'content': 'FINAL'}]
        sample = render_example(TranscriptTokenizer(), messages, 'test')
        positions = validate_spans(sample['tokens'], sample['assistant_spans'])
        targets = ''.join(chr(sample['tokens'][position + 1]) for position in positions)
        self.assertEqual(targets, 'CALL<end>FINAL<end>')
        self.assertEqual([turn['kind'] for turn in sample['supervised_turns']], ['tool_call', 'final_response'])
        self.assertNotIn('TOOL-RESULT', targets)

    def test_invalid_or_overlapping_masks_are_rejected(self):
        for spans in ([], [[0, 2]], [[1, 4], [3, 6]], [[2, 2]], [[1, 8]], [[True, 2]]):
            with self.assertRaises(ValueError):
                validate_spans(list(range(7)), spans)

    def test_context_dependent_template_change_fails_closed(self):
        class Broken(TranscriptTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                tokens = super().apply_chat_template(messages, **kwargs)
                return [999] + tokens if kwargs.get('add_generation_prompt') else tokens
        with self.assertRaises(ValueError):
            render_example(Broken(), [{'role': 'user', 'content': 'TASK'}, {'role': 'assistant', 'content': 'TARGET'}], 'test')

    def test_truncated_valid_json_cannot_pass_or_execute(self):
        row = cases()[12]
        response = json.dumps({'answer': row['expected'], 'explanation': 'Verified.'})
        with patch('core1.evaluation_data.ConfigFixture') as fixture:
            result = grade_generation(response, row, 'length')
            fixture.assert_not_called()
        self.assertFalse(result['correct'])
        self.assertTrue(result['format_valid'])
        self.assertFalse(result['generation_complete'])
        row = cases()[18]
        result = grade_generation(json.dumps({'answer': row['expected'], 'explanation': 'Arithmetic.'}), row, 'length')
        self.assertFalse(result['correct'])

    def test_duplicate_keys_and_nonfinite_json_are_rejected(self):
        for value in ('{"answer":"wrong","answer":"right"}', '{"x":NaN}', '{"x":Infinity}', '{"nested":{"x":1,"x":2}}'):
            with self.assertRaises(ValueError):
                strict_json(value)

    def test_bare_answers_use_the_entire_response(self):
        row = cases()[18]
        self.assertTrue(grade_generation('36', row, 'stop', 'answer_only')['correct'])
        for response in ('The answer is 36.', '36\nExplanation follows.', '{"answer":"36"}'):
            self.assertFalse(grade_generation(response, row, 'stop', 'answer_only')['correct'])
        self.assertFalse(grade_generation('36', row, 'length', 'answer_only')['correct'])
        with self.assertRaises(ValueError):
            grade_generation('anything', cases()[12], 'stop', 'answer_only')

    def test_duplicate_paired_cases_are_not_silently_collapsed(self):
        bank = cases()
        rows = [{'id': row['id'], 'grade': {'correct': True}} for row in bank]
        with self.assertRaises(ValueError):
            paired(rows + [rows[0]], rows, bank)
        with self.assertRaises(ValueError):
            paired(rows, rows, bank + [bank[0]])

    def test_retention_floor_requires_coverage_in_every_family(self):
        bank = cases()
        retention = [row for row in bank if row['split'] == 'retention']
        rows = [{'id': row['id'], 'grade': {'correct': False}} for row in retention]
        self.assertFalse(retention_readiness(rows, bank)['evaluable'])
        for index in (0, 1, 4, 5, 8, 9):
            rows[index]['grade']['correct'] = True
        self.assertTrue(retention_readiness(rows, bank)['evaluable'])
        rows[8]['grade']['correct'] = rows[9]['grade']['correct'] = False
        rows[2]['grade']['correct'] = rows[3]['grade']['correct'] = True
        self.assertFalse(retention_readiness(rows, bank)['evaluable'])
        self.assertFalse(retention_readiness(rows + [rows[0]], bank)['evaluable'])

    def test_training_binding_detects_data_and_parameter_drift(self):
        metadata = {field: 'original' for field in BINDING_FIELDS}
        original = binding(metadata)
        for key in ('examples_sha256', 'parameters', 'model_manifest_sha256', 'review_ledger_sha256', 'checkpoint', 'planned_trained_ids'):
            changed = {**metadata, key: 'changed'}
            self.assertNotEqual(original, binding(changed))
        self.assertEqual(original, binding({**metadata, 'status': 'running'}))

    def test_smoke_order_really_trains_both_execution_authorities(self):
        bank = load_candidates()
        lengths = {row['id']: 100 for row in bank}
        lengths.update({'seed-execution-05': 365, 'seed-execution-09': 349})
        order = update_order(bank, lengths)
        self.assertEqual(order[:4], ['seed-execution-05', 'seed-execution-09', 'seed-execution-01', 'seed-execution-06'])
        self.assertEqual(len(order), len(set(order)))
        self.assertEqual(set(order), set(lengths))

    def test_disk_preflight_prevents_worker_launch(self):
        with TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            save(run_dir / 'metadata.json', {'status': 'running'})
            with patch('core1.supervisor.shutil.disk_usage', return_value=SimpleNamespace(free=3 * GIB)), patch('core1.supervisor.subprocess.Popen') as launch:
                with self.assertRaisesRegex(RuntimeError, 'Insufficient disk'):
                    monitor(['unused'], run_dir, {'minimum_free_disk_gib': 4}, {})
                launch.assert_not_called()
            self.assertFalse(json.loads((run_dir / 'metadata.json').read_text())['worker_started'])

    def test_resume_rejects_wrong_binding_missing_hash_and_corrupt_artifacts(self):
        with TemporaryDirectory() as temporary:
            checkpoint = Path(temporary)
            (checkpoint / 'adapters.safetensors').write_bytes(b'weights')
            (checkpoint / 'optimizer.safetensors').write_bytes(b'optimizer')
            metadata = {'training_binding': 'plan-A'}
            state = {'training_binding': 'plan-A', 'adapter_sha256': sha256(checkpoint / 'adapters.safetensors'), 'optimizer_sha256': sha256(checkpoint / 'optimizer.safetensors')}
            verify_resume_state(checkpoint, state, metadata)
            with self.assertRaisesRegex(RuntimeError, 'different training plan'):
                verify_resume_state(checkpoint, state, {'training_binding': 'plan-B'})
            with self.assertRaisesRegex(RuntimeError, 'hash missing'):
                verify_resume_state(checkpoint, {'training_binding': 'plan-A'}, metadata)
            (checkpoint / 'optimizer.safetensors').write_bytes(b'corrupt')
            with self.assertRaisesRegex(RuntimeError, 'artifact changed'):
                verify_resume_state(checkpoint, state, metadata)

    def test_summary_cannot_advance_at_a_zero_retention_floor(self):
        bank = cases()
        def response(case, correct):
            return {'id': case['id'], 'family': case['family'], 'grade': {'correct': correct, 'format_valid': True},
                    'ttft_seconds': 1., 'first_request_in_process': False, 'finish_reason': 'stop', 'response_seconds': 1.,
                    'generation_tokens': 1, 'mlx_peak_memory_gib': 1., 'process_peak_rss_gib': 1.}
        base = [response(case, False) for case in bank]
        adapted = [response(case, index < 2) for index, case in enumerate(bank)]
        result = summarize({'base_plain': base, 'base_explanation_first': base, 'adapter_plain': adapted, 'adapter_explanation_first': adapted}, bank)
        self.assertTrue(result['advancement_gate']['checks']['reasoning_gain_at_least_two'])
        self.assertFalse(result['advancement_gate']['checks']['retention_control_informative'])
        self.assertFalse(result['advancement_gate']['passed'])

    def test_new_training_cannot_overwrite_an_existing_checkpoint(self):
        with TemporaryDirectory() as temporary:
            run = Path(temporary)
            checkpoint = run / 'checkpoint'
            checkpoint.mkdir()
            weights = checkpoint / 'adapters.safetensors'
            weights.write_bytes(b'preserve these weights')
            save(run / 'metadata.json', {'status': 'prepared', 'checkpoint': str(checkpoint)})
            with patch('core1.trajectory.verify_dependencies'), patch('core1.trajectory.verify_plan'), patch('core1.trajectory.monitor') as launch:
                with self.assertRaisesRegex(ValueError, 'overwrite an existing checkpoint'):
                    train_trajectory(run)
                launch.assert_not_called()
            self.assertEqual(weights.read_bytes(), b'preserve these weights')
