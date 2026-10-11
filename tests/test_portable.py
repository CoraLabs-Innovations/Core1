import importlib.util
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from core1.portable import completion_reason, selected_cases, verify_inputs

class PortableControlTests(unittest.TestCase):
    def test_complete_only_on_actual_eos(self):
        self.assertEqual(completion_reason([1, 2], {2}), 'stop')
        for ids in ([], [2, 1], [1]):
            self.assertEqual(completion_reason(ids, {2}), 'length')

    def test_smoke_and_retention_never_select_final_tests(self):
        self.assertEqual(len(selected_cases('smoke')), 1)
        rows = selected_cases('retention')
        self.assertEqual(len(rows), 12)
        self.assertEqual({r['split'] for r in rows}, {'retention'})

    def test_input_and_dependency_drift_rejected(self):
        metadata = {'input_hashes': {'example':'abc'}, 'hardware': {'packages': {'torch':'x'}}}
        with patch('core1.portable.sha256', return_value='changed'):
            with self.assertRaisesRegex(ValueError, 'input changed'):
                verify_inputs(metadata)
        with patch('core1.portable.sha256', return_value='abc'), patch('core1.portable.doctor', return_value={'packages':{'torch':'y'}}):
            with self.assertRaisesRegex(ValueError, 'dependencies changed'):
                verify_inputs(metadata)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('peft'), 'Portable numerical environment not installed')
class PortableNumericalTests(unittest.TestCase):
    def test_mask_gradients_include_calls_not_tool_results(self):
        import torch
        from types import SimpleNamespace
        from core1.torch_training import supervised_loss
        class Fake(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.zeros(1, 7, 4))
            def forward(self, **kwargs): return SimpleNamespace(logits=self.logits)
        model = Fake()
        loss = supervised_loss(model, {'tokens':[0,1,2,3,1,0,2,1], 'assistant_spans':[[2,4],[6,8]]})
        loss.backward()
        active = model.logits.grad[0].ne(0).any(-1).nonzero().flatten().tolist()
        self.assertEqual(active, [1,2,5,6])

    def test_lora_update_safe_save_reload_tiny_random_model(self):
        import torch
        from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
        from peft import PeftModel
        from core1.torch_training import add_adapter, supervised_loss, save_adapter
        torch.set_num_threads(1)
        torch.manual_seed(17)
        cfg = Qwen3_5TextConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
              num_hidden_layers=1, num_attention_heads=2,num_key_value_heads=1,
              head_dim=16,layer_types=['full_attention'])
        base = Qwen3_5ForCausalLM(cfg)
        initial = {k:v.detach().clone() for k,v in base.state_dict().items()}
        model = add_adapter(base, ['v_proj'])
        trainable = {n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
        self.assertTrue(all('lora_' in n for n in trainable))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        loss = supervised_loss(model, {'tokens':[1,2,3,4,5,6], 'assistant_spans':[[2,4],[5,6]]})
        self.assertTrue(torch.isfinite(loss))
        loss.backward(); optimizer.step(); model.eval()
        self.assertTrue(any(not torch.equal(p,trainable[n]) for n,p in model.named_parameters() if n in trainable))
        x = torch.tensor([[1,2,3]])
        with torch.no_grad(): expected=model(input_ids=x).logits
        with TemporaryDirectory() as d:
            destination = Path(d)/'adapter'
            save_adapter(model,destination)
            with self.assertRaises(FileExistsError): save_adapter(model,destination)
            fresh=Qwen3_5ForCausalLM(cfg); fresh.load_state_dict(initial)
            restored=PeftModel.from_pretrained(fresh,destination,local_files_only=True).eval()
            with torch.no_grad(): actual=restored(input_ids=x).logits
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
# Tests to append once the active model smoke finishes.
@unittest.skipUnless(importlib.util.find_spec('psutil'), 'Portable supervisor dependency not installed')
class PortableSupervisorTests(unittest.TestCase):
    def test_timeout_stops_worker_and_records_resource_evidence(self):
        from core1.portable import monitor
        from types import SimpleNamespace
        with TemporaryDirectory() as d:
            proc = unittest.mock.Mock()
            proc.pid = 99
            proc.returncode = -15
            proc.poll.return_value = None
            process_info = unittest.mock.Mock()
            process_info.memory_info.return_value = SimpleNamespace(rss=1)
            process_info.children.return_value = []
            with patch('core1.portable.subprocess.Popen', return_value=proc), patch('psutil.Process', return_value=process_info), patch('psutil.swap_memory', return_value=SimpleNamespace(used=0)), patch('core1.portable.time.monotonic', side_effect=[0,10]), patch('core1.portable.shutil.disk_usage', return_value=SimpleNamespace(free=100*1024**3)):
                with self.assertRaisesRegex(RuntimeError, 'timeout'):
                    monitor(Path(d), {'timeout_seconds':1,'rss_limit_gib':6,'minimum_free_disk_gib':4,'swap_growth_limit_mib':256})
            proc.terminate.assert_called_once()
            self.assertTrue((Path(d)/'resources.json').is_file())
class PortableCheckpointTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('peft'), 'Torch environment required')
    def test_optimizer_rng_and_next_loss_restore(self):
        import torch
        from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
        from peft import PeftModel
        from core1.torch_training import add_adapter, supervised_loss, save_adapter
        torch.set_num_threads(1);torch.manual_seed(17)
        cfg=Qwen3_5TextConfig(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=1,
            num_attention_heads=2,num_key_value_heads=1,head_dim=16,layer_types=['full_attention'])
        base=Qwen3_5ForCausalLM(cfg)
        original={k:v.detach().clone() for k,v in base.state_dict().items()}
        model=add_adapter(base,['v_proj']);model.train()
        optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-3)
        first={'tokens':[1,2,3,4,5,6],'assistant_spans':[[2,4],[5,6]]}
        next_example={'tokens':[3,2,1,6,5,4],'assistant_spans':[[2,4],[5,6]]}
        loss=supervised_loss(model,first);loss.backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
        with torch.no_grad(): expected=float(supervised_loss(model,next_example))
        with TemporaryDirectory() as d:
            dest=Path(d)/'adapter';save_adapter(model,dest)
            torch.save(optimizer.state_dict(),dest/'optimizer.pt');torch.save(torch.get_rng_state(),dest/'rng.pt')
            expected_random=torch.rand(5)
            fresh=Qwen3_5ForCausalLM(cfg);fresh.load_state_dict(original)
            restored=PeftModel.from_pretrained(fresh,dest,is_trainable=True,local_files_only=True);restored.train()
            resumed=torch.optim.Adam([p for p in restored.parameters() if p.requires_grad],lr=1e-3)
            resumed.load_state_dict(torch.load(dest/'optimizer.pt',weights_only=True))
            torch.set_rng_state(torch.load(dest/'rng.pt',weights_only=True))
            torch.testing.assert_close(torch.rand(5),expected_random,rtol=0,atol=0)
            with torch.no_grad():actual=float(supervised_loss(restored,next_example))
            self.assertEqual(actual,expected)
            for key,state in optimizer.state_dict()['state'].items():
                for name,value in state.items():
                    torch.testing.assert_close(resumed.state_dict()['state'][key][name],value,rtol=0,atol=0)
            before={n:p.detach().clone() for n,p in restored.named_parameters() if p.requires_grad}
            supervised_loss(restored,next_example).backward();resumed.step()
            self.assertTrue(any(not torch.equal(p,before[n]) for n,p in restored.named_parameters() if n in before))

class FrozenInputTests(unittest.TestCase):
    def test_archive_is_exact_and_refuses_overwrite_or_escape(self):
        import hashlib
        from core1.portable import archive_inputs
        with TemporaryDirectory() as d:
            root=Path(d);(root/'config.json').write_bytes(b'original\n')
            digest=hashlib.sha256(b'original\n').hexdigest()
            run=root/'run'
            with patch('core1.portable.ROOT',root):
                archive_inputs(run,{'input_hashes':{'config.json':digest}})
                self.assertEqual((run/'frozen-inputs/config.json').read_bytes(),b'original\n')
                with self.assertRaises(FileExistsError):archive_inputs(run,{'input_hashes':{'config.json':digest}})
                with self.assertRaises(ValueError):archive_inputs(run,{'input_hashes':{'../escape':'bad'}})
                (root/'config.json').write_bytes(b'changed')
                with self.assertRaises(ValueError):archive_inputs(root/'newrun',{'input_hashes':{'config.json':digest}})

@unittest.skipUnless(importlib.util.find_spec('torch'), 'Torch environment required')
class DecodingControlTests(unittest.TestCase):
    def test_presence_penalty_excludes_prompt_and_counts_repetition_once(self):
        import torch
        from core1.decoding import GeneratedPresencePenalty
        processor=GeneratedPresencePenalty(2,2.)
        ids=torch.tensor([[1,2,3,3,4],[4,5,1,1,1]])
        scores=torch.zeros(2,8)
        actual=processor(ids,scores)
        self.assertEqual(actual[0].tolist(),[0,0,0,-2,-2,0,0,0])
        self.assertEqual(actual[1].tolist(),[0,-2,0,0,0,0,0,0])
        self.assertTrue(bool(scores.eq(0).all()))
        torch.testing.assert_close(processor(ids[:,:2],scores),scores)

    def test_greedy_is_not_silently_changed(self):
        from core1.decoding import generation_kwargs
        self.assertEqual(generation_kwargs({},12),{'do_sample':False})
        cfg=generation_kwargs({'sampling':True},12)
        self.assertTrue(cfg['do_sample']);self.assertEqual(cfg['top_k'],20)
