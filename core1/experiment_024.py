"""Experiment 024: ways to stop Core 1 forgetting, compared on the first bank and confirmed once on a second bank.

`boa` (screening) reuses Bank of America data whose test scores have been seen. `jpm` (confirmation) is a bank no
earlier run has touched. Needs a graphics card, except for `data` and `tfidf`.
"""

import argparse
import json
import math
import random
import statistics
import time
from unittest import mock

from . import experiment_023 as bigger
from .decide import metrics
from .experiment_022 import DECISIONS, ORDER, summarize
from .runtime import GIB, ROOT, save, sha256, timestamp

OUT = ROOT / 'runs/024'
DATA = {'boa': ROOT / 'artifacts/cfpb-023/data-all.json', 'jpm': ROOT / 'artifacts/cfpb-024-jpm/data-all.json'}
CAP = {'boa': 6000, 'jpm': 10000}
METHODS = {  # share: part of each later stage that is old examples; pool: stored examples per earlier decision.
    'replay': {'share': 0.25, 'pool': 500},
    'more-replay': {'share': 0.5, 'pool': 2000},
    'distill': {'share': 0.5, 'pool': 2000, 'soft': 0.5},
    'average': {'share': 0.5, 'pool': 2000, 'average': 0.5},
    'separate': {'share': 0.0, 'pool': 0, 'fresh': True},
    'joint': {'share': 0.0, 'pool': 0, 'joint': True},
}


def load(bank):
    data = json.loads(DATA[bank].read_text())
    for name, parts in data.items():
        parts['train'] = parts['train'][:CAP[bank]]
        if bank == 'boa':  # Already seen, so it only serves to choose between methods.
            parts['test'] = parts['test'] + parts['dev']
        for items in parts.values():
            for item in items:
                item['choices'] = DECISIONS[name]['choices']
    return data


def schedule(data, stage, seed, method):
    """Every new example once, plus old ones up to the method's share. The flag marks old examples."""
    rng = random.Random(f'{seed}-{stage}-schedule')
    fresh = [(stage, row, False) for row in data[stage]['train']]
    old = [(name, row, True) for name in ORDER[:ORDER.index(stage)] for row in pool(data, name, seed, method)]
    share = method['share']
    steps = fresh + ([rng.choice(old) for _ in range(round(len(fresh) * share / (1 - share)))] if old else [])
    rng.shuffle(steps)
    return steps


def pool(data, name, seed, method):
    rows = data[name]['train']
    return random.Random(f'{seed}-{name}-pool').sample(rows, min(method['pool'], len(rows)))


class Core1:
    """Experiment 023's recipe, with targets that may be soft and an adapter that can be stored and set back."""

    def __init__(self, size, seed, rate):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(seed)
        path = bigger.HUB / bigger.BASES[size]
        self.torch, self.seed, self.rate, self.step = torch, seed, rate, 16 if size == '2b' else 8
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).cuda()
        self.model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules='all-linear', task_type='CAUSAL_LM'))
        self.weights = [value for value in self.model.parameters() if value.requires_grad]
        self.inner, self.cache = self.model.get_base_model(), {}
        letters = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in 'ABCD']
        assert all(len(letter) == 1 for letter in letters)
        self.letters = torch.tensor([letter[0] for letter in letters], device='cuda')

    def snapshot(self):
        return [value.detach().clone() for value in self.weights]

    def restore(self, stored, part=1.0):
        """part=1 sets the stored adapter back; 0.5 leaves the midpoint of the stored and current adapters."""
        with self.torch.no_grad():
            for value, old in zip(self.weights, stored):
                value.lerp_(old, part)

    def encode(self, name, row):
        key = (name, row['id'])
        if key not in self.cache:
            options = '\n'.join(f'{letter}. {choice}' for letter, choice in zip('ABCD', row['choices']))
            text = f'Customer complaint: "{row["text"]}"\n\n{DECISIONS[name]["question"]}\n{options}\nAnswer with one letter.'
            self.cache[key] = self.tokenizer.apply_chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True)['input_ids']
        return self.cache[key]

    def forward(self, items):
        torch, tokens = self.torch, [self.encode(name, row) for name, row in items]
        width = max(map(len, tokens))
        ids = torch.tensor([line + [0] * (width - len(line)) for line in tokens], device='cuda')
        mask = torch.tensor([[1] * len(line) + [0] * (width - len(line)) for line in tokens], device='cuda')
        with torch.autocast('cuda', torch.bfloat16):
            state = self.inner.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        state = state[torch.arange(len(items)), [len(line) - 1 for line in tokens]].float()
        logits = state @ self.inner.lm_head.weight[self.letters].float().T
        return logits.masked_fill(torch.tensor([[index >= len(row['choices']) for index in range(4)] for _, row in items], device='cuda'), -1e4)

    def score(self, name, rows):
        self.model.eval()
        order, found = sorted(range(len(rows)), key=lambda index: len(self.encode(name, rows[index]))), {}
        with self.torch.no_grad():
            for start in range(0, len(order), 32):
                chosen = order[start:start + 32]
                for index, line in zip(chosen, self.forward([(name, rows[index]) for index in chosen]).log_softmax(-1).tolist()):
                    found[index] = {'scores': line[:len(rows[index]['choices'])], 'gold': rows[index]['choices'].index(rows[index]['answer'])}
        return [found[index] for index in range(len(rows))]

    def learn(self, steps, targets, batch=16):
        """steps: (decision, row, target key). targets maps a key to soft choice probabilities; others use the label."""
        torch = self.torch
        self.model.train()
        batches = []
        for index, start in enumerate(range(0, len(steps), batch * 16)):
            block = sorted(steps[start:start + batch * 16], key=lambda item: len(self.encode(*item[:2])))
            group = [block[at:at + batch] for at in range(0, len(block), batch)]
            random.Random(f'{self.seed}-{index}').shuffle(group)
            batches += group
        optimizer = torch.optim.AdamW(self.weights, lr=self.rate, weight_decay=0.01)
        warm = max(1, len(batches) // 20)
        plan = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda at: min(1, (at + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1, at / len(batches))))))
        for items in batches:
            for start in range(0, len(items), self.step):
                part = items[start:start + self.step]
                want = torch.zeros(len(part), 4, device='cuda')
                for line, (name, row, old) in enumerate(part):
                    want[line, row['choices'].index(row['answer'])] = 1.0
                    soft = targets.get((name, row['id'])) if old else None
                    if soft:
                        want[line] = (1 - soft['part']) * want[line] + soft['part'] * torch.tensor(soft['chances'] + [0.0] * (4 - len(soft['chances'])), device='cuda')
                loss = -(want * self.forward([item[:2] for item in part]).log_softmax(-1).clamp(min=-1e3)).sum() / len(items)
                if not math.isfinite(loss.item()):
                    raise ValueError('Nonfinite loss')
                loss.backward()
            torch.nn.utils.clip_grad_norm_(self.weights, 1.0)
            optimizer.step()
            plan.step()
            optimizer.zero_grad()


def run(core, data, seed, method, trial, keep=None):
    """`learned` is each decision scored right after its stage, which is also what a stored copy per decision would give."""
    started, log, targets, seconds = time.perf_counter(), [], {}, {}

    def evaluate(stage, names):
        log.append({'stage': stage, 'records': {name: {part: core.score(name, data[name][part][:trial]) for part in ('calibration', 'test')} for name in names}})

    if method.get('joint'):
        steps = [(name, row, False) for name in ORDER for row in data[name]['train']]
        random.Random(f'{seed}-joint').shuffle(steps)
        core.learn(steps[:trial], targets)
        for name in ORDER[:-1]:
            evaluate(name, (name,))
        evaluate(ORDER[-1], ORDER)
        return {'log': log, 'seconds': {'total': time.perf_counter() - started}}
    start = core.snapshot()
    for stage in ORDER:
        before, tick = core.snapshot(), time.perf_counter()
        if method.get('fresh'):
            core.restore(start)
        core.learn(schedule(data, stage, seed, method)[:trial], targets)
        if method.get('average') and stage != ORDER[0]:
            core.restore(before, method['average'])
        if method.get('soft') and stage != ORDER[-1]:
            rows = pool(data, stage, seed, method)[:trial]
            for row, record in zip(rows, core.score(stage, rows)):
                targets[stage, row['id']] = {'part': method['soft'], 'chances': [math.exp(value) for value in record['scores']]}
        seconds[stage] = time.perf_counter() - tick
        if keep:
            keep(stage)
        evaluate(stage, ORDER if stage == ORDER[-1] and not method.get('fresh') else (stage,))
        print(stage, {name: round(metrics(item['test'])['accuracy'], 3) for name, item in log[-1]['records'].items()}, round(time.perf_counter() - started), 's', flush=True)
    if method.get('fresh'):  # Every decision keeps its own adapter, so its last score is its first.
        log[-1]['records'] = {name: next(entry['records'][name] for entry in log if entry['stage'] == name) for name in ORDER}
    return {'log': log, 'seconds': {'train': seconds, 'total': time.perf_counter() - started}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('method', choices=('data', 'tfidf', *METHODS))
    parser.add_argument('--bank', choices=tuple(DATA), required=True)
    parser.add_argument('--size', choices=('2b', '4b'), default='2b')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--rate', type=float, default=3e-4)
    parser.add_argument('--source')
    parser.add_argument('--trial', type=int)
    args = parser.parse_args()
    if args.method == 'data':
        with mock.patch.object(bigger, 'DATA', DATA[args.bank].parent):
            bigger.prepare(args.source)
        raise SystemExit
    data, extra = load(args.bank), {}
    label = f'{args.bank}-{args.method}' + ('' if args.method == 'tfidf' else f'-{args.size}') + f'-s{args.seed}'
    if args.method == 'tfidf':
        result = bigger.run_tfidf(data)
    else:
        core = Core1(args.size, args.seed, args.rate)
        keep = (lambda stage: core.model.save_pretrained(OUT / 'adapters' / label / stage)) if args.bank == 'jpm' and not args.trial else None
        result = run(core, data, args.seed, METHODS[args.method], args.trial, keep)
        extra = {'peak_gib': core.torch.cuda.max_memory_allocated() / GIB}
    result = {'bank': args.bank, 'method': args.method, 'size': args.size, 'seed': args.seed, 'rate': args.rate, 'trial': args.trial, 'recorded_at': timestamp(), 'source_sha256': sha256(__file__),
              'data_sha256': sha256(DATA[args.bank]), 'config_sha256': sha256(ROOT / 'configs/experiment-024.json'), **result, **extra}
    result['summary'] = summarize(result['log'])
    save(OUT / ('trial' if args.trial else 'results') / f'{label}.json', result)
    print(json.dumps({'run': label, 'accuracy': result['summary']['accuracy'], 'learned': statistics.mean(item['learned'] for item in result['summary']['decisions'].values()),
                      'forgetting': result['summary']['forgetting'], 'seconds': result.get('seconds')}), flush=True)
