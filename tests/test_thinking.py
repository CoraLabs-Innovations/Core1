import unittest
from core1.thinking import final_span,score_tokens

class Tokenizer:
    def encode(self,text,**kw):return [90 if text=='<think>' else 91]
    def decode(self,ids,**kw):return ''.join({1:'3',2:'6',3:'junk',4:' explanation',99:''}.get(i,'?') for i in ids)

class ThinkingChannelTests(unittest.TestCase):
    def test_only_declared_final_channel_is_scored(self):
        case={'answer_kind':'exact','expected':'36'}
        text,grade,span=score_tokens([3,91,1,2,99],Tokenizer(),case,'stop',True)
        self.assertEqual(text,'36');self.assertTrue(grade['correct']);self.assertEqual(span['reasoning_tokens'],2)
        _,grade,_=score_tokens([1,2,91,3,99],Tokenizer(),case,'stop',True)
        self.assertFalse(grade['correct'])

    def test_missing_duplicate_or_unexpected_boundaries_fail(self):
        for ids in ([1,2],[91,1,91,2],[90,91,1,2]):
            self.assertFalse(final_span(ids,True,90,91)['valid'])
        self.assertFalse(final_span([91,1,2],False,90,91)['valid'])
        self.assertTrue(final_span([1,2],False,90,91)['valid'])

    def test_truncated_correct_final_answer_still_fails(self):
        case={'answer_kind':'exact','expected':'36'}
        _,grade,_=score_tokens([3,91,1,2],Tokenizer(),case,'length',True)
        self.assertFalse(grade['correct']);self.assertFalse(grade['generation_complete'])
        _,grade,_=score_tokens([91,1,2,4,99],Tokenizer(),case,'stop',True)
        self.assertFalse(grade['correct'])
