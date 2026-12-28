"""Experiment 023: the five bank decisions of experiment 022 with 19,000 real training examples and a new Core 1 recipe.

`data` builds the splits from the filtered government archive. Every other arm needs a graphics card, except tfidf.
"""

import argparse
import json
import math
from pathlib import Path
import random
import re
import statistics
import time

from .decide import metrics
from .experiment_022 import DECISIONS, ORDER, macro_f1, summarize
from .runtime import GIB, ROOT, save, sha256, timestamp

DATA, OUT = ROOT / 'artifacts/cfpb-023', ROOT / 'runs/023'
HUB = ROOT / 'artifacts/hub'
BASES = {'2b': 'models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc',
         '4b': 'models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'}
GLINER = HUB / 'models--fastino--GLiNER2.5-Decide/snapshots/9d1bfb848cd16d93ee56ccbc59cd92bf0f284d90'
LIMIT, TRAIN, DEV, CALIBRATION, TEST = 1500, 19000, 300, 300, 600
DEV_FROM, TEST_FROM = '2025-11-01', '2026-03-01'
REPLAY_SHARE, REPLAY_POOL = 0.25, 500
PRODUCT = {'Checking or savings account': 'checking or savings account', 'Credit card': 'credit card', 'Money transfer, virtual currency, or money service': 'money transfer'}
ISSUE = {'Managing an account': 'managing an account', 'Closing an account': 'closing an account', 'Closing your account': 'closing an account',
         'Problem with a lender or other company charging your account': 'unwanted charge', 'Opening an account': 'opening an account',
         'Problem with a purchase shown on your statement': 'disputed purchase', 'Other features, terms, or problems': 'card features or terms', 'Fraud or scam': 'fraud or scam'}


def product(row):
    if row['Product'] == 'Credit card or prepaid card':  # The form's name for both kinds of card until August 2023.
        return 'credit card' if 'credit card' in row['Sub-product'].lower() else None
    return PRODUCT.get(row['Product'])


def prepare(source):
    """Newest complaints are the test, the months before them tuning and calibration, everything older training."""
    rows, seen = [], set()
    for path in sorted(Path(source).glob('*.jsonl')):
        for line in path.open():
            raw = json.loads(line)
            text = raw['Consumer complaint narrative'].strip()
            if product(raw) and len(text) <= LIMIT:
                rows.append({'complaint': text, 'product': product(raw), 'issue': ISSUE.get(raw['Issue'], 'other'), 'date': raw['Date received'], 'id': raw['Complaint ID'],
                             'outcome': 'money back' if raw['Company response to consumer'] == 'Closed with monetary relief' else 'other'})
    kept, side = {'test': [], 'dev': [], 'calibration': [], 'train': []}, random.Random('dev-or-calibration')
    for row in sorted(rows, key=lambda row: (row['date'], row['id']), reverse=True):
        key = re.sub(r'x{2,}|[^a-z]+', ' ', row['complaint'].lower())  # Redaction marks, digits and punctuation do not make a copy new.
        key = ' '.join(key.split())
        if key and key not in seen:
            seen.add(key)
            kept['test' if row['date'] >= TEST_FROM else side.choice(('dev', 'calibration')) if row['date'] >= DEV_FROM else 'train'].append(row)
    data = {}
    for name, decision in DECISIONS.items():
        def usable(part):
            return [{'text': row['complaint'], 'answer': decision['label'](row), 'id': row['id'], 'date': row['date']} for row in kept[part]
                    if row['product'] in decision['products'] and decision['label'](row) in decision['choices']]
        parts = {part: usable(part) for part in kept}
        for part in ('test', 'dev', 'calibration'):
            random.Random(f'{part}-{name}').shuffle(parts[part])
        data[name] = {'train': parts['train'], 'dev': parts['dev'][:DEV], 'calibration': parts['calibration'][:CALIBRATION], 'test': parts['test'][:TEST]}
    save(DATA / 'data-all.json', data)
    left = TRAIN  # An equal share each; what a rare decision cannot fill goes to the others. The most recent are kept.
    for index, name in enumerate(sorted(data, key=lambda name: len(data[name]['train']))):
        data[name]['train'] = data[name]['train'][:left // (len(data) - index)]
        left -= len(data[name]['train'])
    save(DATA / 'data.json', data)
    for name, parts in data.items():
        print(name, {part: (len(items), min(item['date'] for item in items), max(item['date'] for item in items)) for part, items in parts.items()},
              {part: {choice: round(sum(item['answer'] == choice for item in parts[part]) / len(parts[part]), 2) for choice in DECISIONS[name]['choices']} for part in ('train', 'test')})


def load(name='data'):
    data = json.loads((DATA / f'{name}.json').read_text())
    for name, parts in data.items():
        for items in parts.values():
            for item in items:
                item['choices'] = DECISIONS[name]['choices']
    return data


def schedule(data, stage, seed, epochs):
    """Every new example `epochs` times, with a quarter of all examples drawn from up to 500 stored per earlier decision."""
    rng = random.Random(f'{seed}-{stage}-schedule')
    fresh = [(stage, row) for _ in range(epochs) for row in data[stage]['train']]
    pool = [(name, row) for name in ORDER[:ORDER.index(stage)] for row in random.Random(f'{seed}-{name}-pool').sample(data[name]['train'], min(REPLAY_POOL, len(data[name]['train'])))]
    steps = fresh + ([rng.choice(pool) for _ in range(round(len(fresh) * REPLAY_SHARE / (1 - REPLAY_SHARE)))] if pool else [])
    rng.shuffle(steps)
    return steps


def drive(data, seed, epochs, score, learn, tune, trial):
    """Tuning runs only ever see the dev split; the test split is scored in final runs alone."""
    started, log, seconds = time.perf_counter(), [], {'train': {}, 'evaluate': 0.0}
    stages = ORDER[:2] if tune or trial else ORDER
    parts = ('dev',) if tune or trial else ('calibration', 'test')

    def evaluate(stage, names):
        tick = time.perf_counter()
        log.append({'stage': stage, 'records': {name: {part: score(name, data[name][part][:trial]) for part in parts} for name in names}})
        seconds['evaluate'] += time.perf_counter() - tick

    evaluate('untrained', stages)
    for stage in stages:
        steps = schedule(data, stage, seed, epochs)[:trial]
        tick = time.perf_counter()
        learn(steps)
        seconds['train'][stage] = time.perf_counter() - tick
        evaluate(stage, stages if stage == stages[-1] else (stage,))
        print(stage, {name: round(metrics(item[parts[-1]])['accuracy'], 3) for name, item in log[-1]['records'].items()}, round(time.perf_counter() - started), 's', flush=True)
    return {'log': log, 'seconds': {**seconds, 'total': time.perf_counter() - started}}


def run_core1(size, data, seed, epochs, rate, tune, trial):
    """One adapter over every layer, trained on the choice itself: options are lettered and the loss compares only their letters."""
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.nn import functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    path = HUB / BASES[size]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).cuda()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules='all-linear', task_type='CAUSAL_LM'))
    weights = [value for value in model.parameters() if value.requires_grad]
    inner = model.get_base_model()
    letters = [tokenizer.encode(letter, add_special_tokens=False) for letter in 'ABCD']
    assert all(len(letter) == 1 for letter in letters)
    letters = torch.tensor([letter[0] for letter in letters], device='cuda')
    cache = {}

    def encode(name, row):
        key = (name, row['id'])
        if key not in cache:
            options = '\n'.join(f'{letter}. {choice}' for letter, choice in zip('ABCD', row['choices']))
            text = f'Customer complaint: "{row["text"]}"\n\n{DECISIONS[name]["question"]}\n{options}\nAnswer with one letter.'
            cache[key] = tokenizer.apply_chat_template([{'role': 'user', 'content': text}], add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True)['input_ids']
        return cache[key]

    def forward(items):
        """Letter scores after the prompt; options a decision does not have are masked out."""
        tokens = [encode(name, row) for name, row in items]
        width = max(map(len, tokens))
        ids = torch.tensor([line + [0] * (width - len(line)) for line in tokens], device='cuda')
        mask = torch.tensor([[1] * len(line) + [0] * (width - len(line)) for line in tokens], device='cuda')
        with torch.autocast('cuda', torch.bfloat16):
            state = inner.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        state = state[torch.arange(len(items)), [len(line) - 1 for line in tokens]].float()
        logits = state @ inner.lm_head.weight[letters].float().T
        return logits.masked_fill(torch.tensor([[index >= len(row['choices']) for index in range(4)] for _, row in items], device='cuda'), -1e4)

    def score(name, rows):
        model.eval()
        order, found = sorted(range(len(rows)), key=lambda index: len(encode(name, rows[index]))), {}
        with torch.no_grad():
            for start in range(0, len(order), 32):
                chosen = order[start:start + 32]
                for index, line in zip(chosen, forward([(name, rows[index]) for index in chosen]).log_softmax(-1).tolist()):
                    row = rows[index]
                    found[index] = {'scores': line[:len(row['choices'])], 'gold': row['choices'].index(row['answer'])}
        return [found[index] for index in range(len(rows))]

    def learn(steps, batch=16, step=16 if size == '2b' else 8):
        model.train()
        blocks = [sorted(steps[start:start + batch * 16], key=lambda item: len(encode(*item))) for start in range(0, len(steps), batch * 16)]
        batches = []  # Similar lengths share a batch, in random order within each block of sixteen.
        for index, block in enumerate(blocks):
            group = [block[start:start + batch] for start in range(0, len(block), batch)]
            random.Random(f'{seed}-{index}').shuffle(group)
            batches += group
        optimizer = torch.optim.AdamW(weights, lr=rate, weight_decay=0.01)
        warm = max(1, len(batches) // 20)
        plan = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1, (step + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1, step / len(batches))))))
        for items in batches:
            for start in range(0, len(items), step):  # Smaller pieces for the larger model; their gradients add up to the same batch.
                part = items[start:start + step]
                loss = F.cross_entropy(forward(part), torch.tensor([row['choices'].index(row['answer']) for _, row in part], device='cuda'), reduction='sum') / len(items)
                if not math.isfinite(loss.item()):
                    raise ValueError('Nonfinite loss')
                loss.backward()
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            plan.step()
            optimizer.zero_grad()

    result = drive(data, seed, epochs, score, learn, tune, trial)
    if not tune and not trial:
        model.save_pretrained(OUT / 'adapters' / f'core1-{size}-{sum(len(parts["train"]) for parts in data.values())}-s{seed}')
    return {**result, 'peak_gib': torch.cuda.max_memory_allocated() / GIB}


def run_gliner(data, seed, epochs, rate, tune, trial):
    """The vendor trainer with its adapter option, as in experiment 022, on the same examples as Core 1."""
    import gc
    import tempfile
    import torch
    from gliner2 import AutoExtractor
    from gliner2.classification import ClassificationSchema
    from gliner2.classification.compiler import compile_schema
    from gliner2.classification.scoring import ClassificationScorer
    from gliner2.training.trainer import ExtractorTrainer, TrainingConfig
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer
    model = AutoExtractor.from_pretrained(str(GLINER)).to('cuda')
    schemas = {name: compile_schema(ClassificationSchema().single(name, DECISIONS[name]['choices'], instruction=DECISIONS[name]['question'])) for name in ORDER}
    state = {'trained': model}

    class Trainer(ExtractorTrainer):
        def _setup_lora(self):  # The vendor's continuation check misreads module names once the adapter is attached.
            if not isinstance(self.model, PeftModel):
                return super()._setup_lora()
            self.lora_layers = {name: module for name, module in self.model.named_modules() if isinstance(module, LoraLayer)}
            self.model._lora_layers = self.lora_layers
            assert all(parameter.requires_grad == ('lora_' in name) for name, parameter in self.model.named_parameters())

    def score(name, rows):
        model.eval()
        found = ClassificationScorer(model).batch_score([row['text'] for row in rows], schemas[name], batch_size=16)
        return [{'scores': [item.logit(name, choice) for choice in row['choices']], 'gold': row['choices'].index(row['answer'])} for item, row in zip(found, rows)]

    def learn(steps):
        rows = [{'input': row['text'], 'output': {'classifications': [{'task': name, 'labels': row['choices'], 'prompt': DECISIONS[name]['question'], 'true_label': [row['answer']]}]}}
                for name, row in steps]
        with tempfile.TemporaryDirectory() as directory:
            config = TrainingConfig(output_dir=directory, num_epochs=1, batch_size=8, gradient_accumulation_steps=1, use_lora=True, task_lr=rate, fp16=False, bf16=False,
                                    eval_strategy='no', save_best=False, seed=seed)
            trainer = Trainer(state['trained'], config)
            trainer.train(train_data=rows)
            state['trained'] = trainer.model
        gc.collect()
        torch.cuda.empty_cache()

    return {**drive(data, seed, epochs, score, learn, tune, trial), 'peak_gib': torch.cuda.max_memory_allocated() / GIB}


def run_tfidf(data):
    """One separate word-count model per decision; its strength is picked on the dev split."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    final, picked = {}, {}
    for name in ORDER:
        fitted = {}
        for strength in (0.3, 1, 3, 10):
            fitted[strength] = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2), LogisticRegression(C=strength, max_iter=2000))
            fitted[strength].fit([row['text'] for row in data[name]['train']], [row['answer'] for row in data[name]['train']])
        dev = {strength: fitted[strength].score([row['text'] for row in data[name]['dev']], [row['answer'] for row in data[name]['dev']]) for strength in fitted}
        best = max(dev, key=dev.get)
        picked[name], known, final[name] = {'strength': best, 'dev': dev}, list(fitted[best].classes_), {}
        for part in ('calibration', 'test'):
            table = fitted[best].predict_proba([row['text'] for row in data[name][part]])
            final[name][part] = [{'scores': [math.log(max(line[known.index(choice)], 1e-9)) if choice in known else -20.0 for choice in row['choices']],
                                  'gold': row['choices'].index(row['answer'])} for line, row in zip(table, data[name][part])]
    return {'log': [{'stage': name, 'records': {done: final[done] for done in ORDER[:index + 1]}} for index, name in enumerate(ORDER)], 'picked': picked}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('data', 'core1-2b', 'core1-4b', 'gliner', 'tfidf'))
    parser.add_argument('--source')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--rate', type=float)
    parser.add_argument('--tune', action='store_true', help='first two decisions, dev split only')
    parser.add_argument('--all', action='store_true', help='every usable training example instead of 19,000')
    parser.add_argument('--trial', type=int, help='tiny run on this many items, dev split only')
    args = parser.parse_args()
    if args.arm == 'data':
        prepare(args.source)
        raise SystemExit
    source = 'data-all' if args.all else 'data'
    data, options = load(source), (args.seed, args.epochs, args.rate, args.tune, args.trial)
    result = run_tfidf(data) if args.arm == 'tfidf' else run_gliner(data, *options) if args.arm == 'gliner' else run_core1(args.arm[-2:], data, *options)
    name = args.arm + ('-all' if args.all else '')
    result = {'arm': name, 'seed': args.seed, 'epochs': args.epochs, 'rate': args.rate, 'recorded_at': timestamp(), 'source_sha256': sha256(__file__),
              'data_sha256': sha256(DATA / f'{source}.json'), 'config_sha256': sha256(ROOT / 'configs/experiment-023.json'), **result}
    if args.tune or args.trial:
        last = result['log'][-1]['records']
        result['dev'] = {name: {'accuracy': metrics(parts['dev'])['accuracy'], 'macro_f1': macro_f1(parts['dev'])} for name, parts in last.items()}
        result['dev']['mean'] = statistics.mean(value['accuracy'] for value in result['dev'].values())
        save(OUT / ('trial' if args.trial else 'tune') / f'{args.arm}-e{args.epochs}-r{args.rate}.json', result)
        print(json.dumps({'arm': args.arm, 'epochs': args.epochs, 'rate': args.rate, 'dev': result['dev'], 'seconds': result['seconds'], 'peak': result.get('peak_gib')}), flush=True)
    else:
        result['summary'] = summarize(result['log'])
        save(OUT / 'results' / f'{name}-s{args.seed}.json', result)
        print(json.dumps({'arm': name, 'seed': args.seed, 'accuracy': result['summary']['accuracy'], 'forgetting': result['summary']['forgetting'], 'seconds': result.get('seconds')}), flush=True)
