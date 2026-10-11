import importlib.util
import unittest
from core1.budget_control import reasoning_allowance, generate_controlled


class BudgetPlanTests(unittest.TestCase):
    def test_budget_reserves_delimiter_and_answer(self):
        self.assertEqual(reasoning_allowance(768,64),703)
        for total,reserve in [(1,1),(65,64),(768,0),(True,1),(768,1.5)]:
            with self.assertRaises(ValueError):reasoning_allowance(total,reserve)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional torch is not installed')
class ControllerTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch=torch
        self.inputs={'input_ids':torch.tensor([[0,7]]),'attention_mask':torch.tensor([[0,1]])}

    def model(self, sequences):
        torch=self.torch
        class FakeModel:
            def __init__(self):self.calls=[]
            def generate(self,**kwargs):
                self.calls.append(kwargs)
                tail=sequences[len(self.calls)-1]
                assert len(tail)<=kwargs['max_new_tokens']
                return torch.cat([kwargs['input_ids'],kwargs['input_ids'].new_tensor([tail])],dim=1)
        return FakeModel()

    def run_control(self,model):
        return generate_controlled(model,self.inputs,total=10,final_reserve=4,closing_id=91,eos_ids={99},pad_token_id=0)

    def test_forced_boundary_counts_inside_cap_and_records_prefill(self):
        model=self.model([[3]*5,[1,2,4,99]])
        ids,info=self.run_control(model)
        self.assertEqual(ids,[3]*5+[91,1,2,4,99]);self.assertEqual(len(ids),10)
        self.assertTrue(info['forced_boundary']);self.assertEqual(info['injected_tokens'],1)
        self.assertEqual(info['model_generated_tokens'],9);self.assertEqual(info['prefill_input_tokens'],10)
        self.assertEqual(model.calls[1]['attention_mask'].tolist(),[[0,1,1,1,1,1,1,1]])
        self.assertEqual(model.calls[1]['max_new_tokens'],4)

    def test_natural_boundary_is_not_injected_twice(self):
        model=self.model([[3,91],[1,99]])
        ids,info=self.run_control(model)
        self.assertEqual(ids,[3,91,1,99]);self.assertFalse(info['forced_boundary'])
        self.assertEqual(info['injected_tokens'],0);self.assertEqual(model.calls[1]['max_new_tokens'],8)
        self.assertEqual(info['model_generated_tokens'],4)

    def test_eos_before_boundary_does_not_retry_or_fabricate_answer(self):
        model=self.model([[3,99]])
        ids,info=self.run_control(model)
        self.assertEqual(ids,[3,99]);self.assertEqual(info['model_calls'],1)
        self.assertFalse(info['forced_boundary'])

    def test_total_cap_does_not_make_truncated_final_answer_correct(self):
        from core1.thinking import score_tokens
        from test_thinking import Tokenizer
        model=self.model([[3]*5,[1,2,1,2]])
        ids,info=self.run_control(model)
        _,grade,_=score_tokens(ids,Tokenizer(),{'answer_kind':'exact','expected':'3636'},'length',True)
        self.assertEqual(len(ids),10);self.assertFalse(grade['correct'])

    def test_ambiguous_boundary_and_unsupported_batch_rejected(self):
        with self.assertRaises(ValueError):self.run_control(self.model([[91,3,91]]))
        with self.assertRaises(ValueError):generate_controlled(self.model([]),{'input_ids':self.torch.ones((2,3),dtype=self.torch.long)},total=10,final_reserve=4,closing_id=91,eos_ids={99},pad_token_id=0)
