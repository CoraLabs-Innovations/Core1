"""Reject mismatched model controls before loading any weights."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core1.precision_diagnostic import check_compatibility, verify_artifact
from core1.runtime import sha256


class PrecisionTests(unittest.TestCase):
    def test_comparison_requires_matching_tokenizer_and_architecture(self):
        manifest = {'files': {name: {'sha256': name} for name in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'vocab.json')}}
        base = {'text_config': {'hidden_size': 2048}, 'quantization': {'bits': 4}, 'quantization_config': {'bits': 4}}
        candidate = {**base, 'quantization': {'bits': 8}, 'quantization_config': {'bits': 8}}
        check_compatibility(manifest, manifest, base, candidate)
        changed = copy.deepcopy(manifest)
        changed['files']['chat_template.jinja']['sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'tokenizer'):
            check_compatibility(manifest, changed, base, candidate)
        with self.assertRaisesRegex(ValueError, 'architecture'):
            check_compatibility(manifest, manifest, base, {**candidate, 'text_config': {'hidden_size': 4096}})
        with self.assertRaisesRegex(ValueError, '8-bit'):
            check_compatibility(manifest, manifest, base, base)

    def test_manifest_identity_and_weight_hash_are_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'weights').mkdir()
            weight = root / 'weights/model.safetensors'
            weight.write_bytes(b'fixture')
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'model_id': 'candidate', 'revision': 'pinned', 'snapshot': 'weights',
                'files': {'model.safetensors': {'sha256': sha256(weight)}}}))
            artifact = {'manifest': 'manifest.json', 'manifest_sha256': sha256(manifest), 'model_id': 'candidate', 'revision': 'pinned', 'weight_sha256': sha256(weight)}
            with patch('core1.precision_diagnostic.ROOT', root):
                self.assertEqual(verify_artifact(artifact), root / 'weights')
                with self.assertRaisesRegex(ValueError, 'identity'):
                    verify_artifact({**artifact, 'revision': 'other'})
                with self.assertRaisesRegex(ValueError, 'declared experiment hash'):
                    verify_artifact({**artifact, 'weight_sha256': 'different'})
                weight.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'artifact changed'):
                    verify_artifact(artifact)
                manifest.write_text('{}')
                with self.assertRaisesRegex(ValueError, 'manifest changed'):
                    verify_artifact(artifact)
