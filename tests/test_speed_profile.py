import unittest,importlib.util
from core1.decoding import generation_kwargs
class SpeedProfileTests(unittest.TestCase):
 def test_invalid_profile(self):
  with self.assertRaises(ValueError):generation_kwargs({'sampling':True,'sampling_profile':'bad'},2)
  with self.assertRaises(ValueError):generation_kwargs({'sampling':True,'sampling_profile':'thinking_text'},2)
 @unittest.skipUnless(importlib.util.find_spec('transformers'),'optional dependency')
 def test_profiles_preserve_legacy(self):
  a=generation_kwargs({'sampling':True},3)
  self.assertEqual(a['top_p'],1.0);self.assertEqual(a['logits_processor'][0].penalty,2.0)
  b=generation_kwargs({'sampling':True,'enable_thinking':True,'sampling_profile':'thinking_text'},3)
  self.assertEqual(b['top_p'],.95);self.assertEqual(b['logits_processor'][0].penalty,1.5)
  self.assertEqual(b['logits_processor'][0].prompt_length,3)
  self.assertEqual(b['temperature'],1.0);self.assertEqual(b['top_k'],20)
