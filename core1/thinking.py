"""Strict reasoning-channel parsing; never extract candidate answers from prose."""
from .responses import grade_generation


def final_span(ids, thinking, opening_id, closing_id):
    if opening_id == closing_id:
        raise ValueError('Reasoning delimiters must be distinct')
    if thinking:
        if ids.count(closing_id) != 1 or opening_id in ids:
            return {'valid':False,'final_ids':[],'reasoning_tokens':len(ids),'reason':'Missing or ambiguous reasoning boundary'}
        end=ids.index(closing_id)
        return {'valid':True,'final_ids':ids[end+1:],'reasoning_tokens':end+1,'reason':None}
    if opening_id in ids or closing_id in ids:
        return {'valid':False,'final_ids':[],'reasoning_tokens':0,'reason':'Unexpected reasoning delimiter in non-thinking arm'}
    return {'valid':True,'final_ids':ids,'reasoning_tokens':0,'reason':None}


def score_tokens(ids, tokenizer, record, finish_reason, thinking):
    start=tokenizer.encode('<think>',add_special_tokens=False)
    stop=tokenizer.encode('</think>',add_special_tokens=False)
    if len(start)!=1 or len(stop)!=1:
        raise ValueError('Pinned tokenizer must provide single-token reasoning delimiters')
    span=final_span(ids,thinking,start[0],stop[0])
    text=tokenizer.decode(span['final_ids'],skip_special_tokens=True)
    grade=grade_generation(text,record,finish_reason,'answer_only')
    if not span['valid']:
        grade.update(correct=False,format_valid=False)
    grade['channel_valid']=span['valid']
    return text,grade,{k:v for k,v in span.items() if k!='final_ids'}
