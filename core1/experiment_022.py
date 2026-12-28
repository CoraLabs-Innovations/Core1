"""Experiment 022: Core 1 and GLiNER2.5-Decide learn the same five real bank decisions one after another.

Runs under two environments: the Core 1 venv (MLX) and artifacts/gliner-venv (torch). Only the standard library is
imported at module level so both can share the data, the replay draws and the report.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

from .decide import answer_set, conformal_report, conformal_threshold, fit_calibration, metrics, probabilities
from .runtime import GIB, ROOT, save, sha256, swap_mib as mac_swap_mib, timestamp, verified_model

SOURCE = ROOT / 'artifacts/cfpb-boa'
OUT = ROOT / 'runs/022'
GLINER = ROOT / 'artifacts/hub/models--fastino--GLiNER2.5-Decide/snapshots/9d1bfb848cd16d93ee56ccbc59cd92bf0f284d90'
LIMIT, TRAIN, CALIBRATION, TEST = 1500, 120, 60, 120
UPDATES, REPLAY_SHARE, REPLAY_POOL = 600, 0.25, 60
ACCOUNT, CARD, TRANSFER = 'checking or savings account', 'credit card', 'money transfer'
DECISIONS = {
    'desk': {'question': 'Which desk handles this complaint?', 'products': (ACCOUNT, CARD, TRANSFER),
             'label': lambda row: {ACCOUNT: 'Orion', CARD: 'Vega', TRANSFER: 'Lyra'}[row['product']], 'choices': ['Orion', 'Vega', 'Lyra']},
    'account_issue': {'question': 'What is this bank account complaint mainly about?', 'products': (ACCOUNT,), 'label': lambda row: row['issue'],
                      'choices': ['managing an account', 'closing an account', 'unwanted charge', 'opening an account']},
    'card_issue': {'question': 'What is this credit card complaint mainly about?', 'products': (CARD,), 'label': lambda row: row['issue'],
                   'choices': ['disputed purchase', 'card features or terms', 'closing an account', 'other']},
    'transfer_fraud': {'question': 'Is this money transfer complaint about fraud or a scam?', 'products': (TRANSFER,),
                       'label': lambda row: 'fraud or scam' if row['issue'] == 'fraud or scam' else 'something else', 'choices': ['fraud or scam', 'something else']},
    'refund': {'question': 'Did the bank give this customer money back?', 'products': (ACCOUNT, CARD, TRANSFER),
               'label': lambda row: 'yes' if row['outcome'] == 'money back' else 'no', 'choices': ['yes', 'no']},
}
ORDER = tuple(DECISIONS)
FROZEN = {}  # Lower-layer states, reused when one process runs several arms on the same seed.


def swap_mib():
    return mac_swap_mib() if sys.platform == 'darwin' else 0.0


def read(name):
    csv.field_size_limit(10 ** 9)
    with (SOURCE / f'{name}.csv').open(newline='') as source:
        return list(csv.DictReader(source))


def build(seed, training, held_out):
    """Same rows for every arm. Test rows are fixed; the data seed only draws training and calibration rows."""
    texts, clean = set(), {'train': [], 'test': []}
    for part, rows in (('test', held_out), ('train', training)):
        for row in rows:
            key = ' '.join(row['complaint'].lower().split())
            if len(row['complaint']) <= LIMIT and key not in texts:
                texts.add(key)
                clean[part].append(row)
    data = {}
    for name, decision in DECISIONS.items():
        def pick(rows, rng):
            usable = [{'text': row['complaint'].strip(), 'answer': decision['label'](row), 'choices': decision['choices'], 'id': row['complaint_id']}
                      for row in rows if row['product'] in decision['products'] and decision['label'](row) in decision['choices']]
            rng.shuffle(usable)
            return usable
        drawn = pick(clean['train'], random.Random(f'{seed}-{name}'))
        data[name] = {'train': drawn[:TRAIN], 'calibration': drawn[TRAIN:TRAIN + CALIBRATION],
                      'test': pick(clean['test'], random.Random(f'test-{name}'))[:TEST]}
    return data


def schedule(data, stage, seed, replay):
    """The (decision, row) pairs seen while learning one decision, identical for both models."""
    rng = random.Random(f'{seed}-{stage}-schedule')
    pool = [(name, row) for name in ORDER[:ORDER.index(stage)] for row in data[name]['train'][:REPLAY_POOL]]
    fresh = [(stage, row) for row in data[stage]['train']]
    return [rng.choice(pool) if replay and pool and rng.random() < REPLAY_SHARE else rng.choice(fresh) for _ in range(UPDATES)]


def prompt(name, row):
    return f'Customer complaint: "{row["text"]}"\n\n{DECISIONS[name]["question"]} Answer with one of: {", ".join(row["choices"])}.'


def run_core1(seed, replay, limit=None, stages=ORDER):
    """decide.py's recipe. Layers below the adapter never change, so their output is computed once and reused."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from .decide import Decider
    decider = Decider(memory_gib=6, seed=seed)
    mx.set_cache_limit(GIB)
    text = decider.model.language_model.model
    split = len(text.layers) - decider.config['num_layers']
    hidden, memory = FROZEN.setdefault(seed, {}), []

    def through(layers, state):
        for layer in layers:
            state = layer(state, mask=None if layer.is_linear else 'causal')
        return state

    def features(name, row):
        """Frozen lower-layer states: the shared prompt once, then each choice's own tokens."""
        key = (name, row['id'])
        if key not in hidden:
            samples = [decider.sample(prompt(name, row), choice) for choice in row['choices']]
            start = samples[0]['assistant_spans'][0][0]
            assert all(sample['tokens'][:start] == samples[0]['tokens'][:start] and sample['assistant_spans'] == [[start, len(sample['tokens'])]] for sample in samples)
            width = max(len(sample['tokens']) for sample in samples) - 1
            # Every layer is causal, so padding on the right cannot change the states that are kept.
            state = through(text.layers[:split], text.embed_tokens(mx.array([(sample['tokens'][:-1] + [0] * width)[:width] for sample in samples])))
            targets = [mx.array(sample['tokens'][start:]) for sample in samples]
            hidden[key] = (mx.contiguous(state[:1, :start]), [mx.contiguous(state[index:index + 1, start:start + target.size - 1]) for index, target in enumerate(targets)], targets)
            mx.eval(hidden[key])
        return hidden[key]

    def losses(state, start, targets):
        """Per-token loss of each choice; the first answer token is predicted from the last prompt position."""
        state = text.norm(through(text.layers[split:], state)[:, start - 1:])
        logits = text.embed_tokens.as_linear(state)
        return [nn.losses.cross_entropy(logits[index, :target.size], target, reduction='none') for index, target in enumerate(targets)]

    def score(name, rows):
        records = []
        for row in rows:
            shared, own, targets = features(name, row)
            width = max(item.shape[1] for item in own)
            batch = mx.concatenate([mx.concatenate([shared, mx.pad(item, ((0, 0), (0, width - item.shape[1]), (0, 0)))], axis=1) for item in own])
            values = [loss.sum() for loss in losses(batch, shared.shape[1], targets)]
            mx.eval(values)
            records.append({'scores': [-float(value.item()) for value in values], 'lengths': [target.size for target in targets], 'gold': row['choices'].index(row['answer'])})
        return records

    def example(name, row):
        shared, own, targets = features(name, row)
        index = row['choices'].index(row['answer'])
        return mx.concatenate([shared, own[index]], axis=1), shared.shape[1], [targets[index]]

    def learn(steps):
        grad = nn.value_and_grad(decider.model, lambda model, item: losses(*item)[0].mean())
        optimizer = optim.Adam(learning_rate=1e-4)
        for name, row in steps:
            features(name, row)  # Computed in evaluation mode, whose fast kernel has no gradient.
        decider.model.train()
        for name, row in steps:
            value, grads = grad(decider.model, example(name, row))
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            optimizer.update(decider.model, grads)
            mx.eval(value, decider.model.trainable_parameters(), optimizer.state)
            if not math.isfinite(value.item()):
                raise ValueError('Nonfinite loss')
        decider.model.eval()
        memory.append(mx.get_peak_memory() / GIB)

    return drive(seed, replay, score, learn, lambda: {'peak_mlx_gib': max(memory)}, limit, stages)


def run_core1_torch(seed, replay, limit=None, stages=ORDER, device='cuda'):
    """The same recipe through core1.torch_port, for a server without Apple hardware."""
    import torch
    from .torch_port import TorchDecider
    decider = TorchDecider(verified_model(), device=device, seed=seed)
    hidden = FROZEN.setdefault(seed, {})

    def features(name, row):
        key = (name, row['id'])
        if key not in hidden:
            hidden[key] = decider.frozen(prompt(name, row), row['choices'])
        return hidden[key]

    def score(name, rows):
        records = []
        with torch.no_grad():
            for row in rows:
                losses = decider.losses(*features(name, row))
                records.append({'scores': [-loss.sum().item() for loss in losses], 'lengths': [len(loss) for loss in losses], 'gold': row['choices'].index(row['answer'])})
        return records

    def learn(steps):
        # MLX's Adam omits bias correction by default, so early steps are larger than torch.optim.Adam's.
        weights = decider.parameters()
        first, second = [torch.zeros_like(weight) for weight in weights], [torch.zeros_like(weight) for weight in weights]
        for name, row in steps:
            state, start, targets = features(name, row)
            index = row['choices'].index(row['answer'])
            loss = decider.losses(state[index:index + 1, :start + len(targets[index]) - 1], start, [targets[index]])[0].mean()
            grads = torch.autograd.grad(loss, weights)
            if not math.isfinite(loss.item()):
                raise ValueError('Nonfinite loss')
            norm = torch.sqrt(sum(grad.square().sum() for grad in grads))
            scale = torch.clamp(1.0 / (norm + 1e-6), max=1.0)
            with torch.no_grad():
                for weight, grad, m, v in zip(weights, grads, first, second):
                    m.mul_(0.9).add_(grad * scale, alpha=0.1)
                    v.mul_(0.999).add_((grad * scale).square(), alpha=0.001)
                    weight.sub_(1e-4 * m / (v.sqrt() + 1e-8))

    return drive(seed, replay, score, learn, lambda: {'peak_gib': torch.cuda.max_memory_allocated() / GIB} if device == 'cuda' else dict, limit, stages)


def run_gliner(seed, replay, limit=None, stages=ORDER):
    import gc
    import tempfile
    import torch
    from gliner2 import AutoExtractor
    from gliner2.classification import ClassificationSchema
    from gliner2.classification.compiler import compile_schema
    from gliner2.classification.scoring import ClassificationScorer
    from peft import PeftModel
    from peft.tuners.lora import LoraLayer
    from gliner2.training.trainer import ExtractorTrainer, TrainingConfig
    device = 'cuda' if torch.cuda.is_available() else 'mps'
    model = AutoExtractor.from_pretrained(str(GLINER)).to(device)
    schemas = {name: compile_schema(ClassificationSchema().single(name, DECISIONS[name]['choices'], instruction=DECISIONS[name]['question'])) for name in ORDER}

    state = {'trained': model}  # The first stage adds one adapter to `model` in place; later stages keep training it.

    class Trainer(ExtractorTrainer):
        def _setup_device(self):  # The vendor trainer falls back to the CPU on a Mac.
            self.device, self.is_distributed = torch.device(device), False
            self.model.to(self.device)

        def _setup_lora(self):  # The vendor's continuation check misreads module names once the adapter is attached.
            if not isinstance(self.model, PeftModel):
                return super()._setup_lora()
            self.lora_layers = {name: module for name, module in self.model.named_modules() if isinstance(module, LoraLayer)}
            self.model._lora_layers = self.lora_layers
            assert all(parameter.requires_grad == ('lora_' in name) for name, parameter in self.model.named_parameters())

    def score(name, rows):
        found = ClassificationScorer(model).batch_score([row['text'] for row in rows], schemas[name], batch_size=8)
        return [{'scores': [item.logit(name, choice) for choice in row['choices']], 'gold': row['choices'].index(row['answer'])} for item, row in zip(found, rows)]

    def learn(steps):
        rows = [{'input': row['text'], 'output': {'classifications': [{'task': name, 'labels': row['choices'], 'prompt': DECISIONS[name]['question'],
                                                                      'true_label': [row['answer']]}]}} for name, row in steps]
        with tempfile.TemporaryDirectory() as directory:
            config = TrainingConfig(output_dir=directory, num_epochs=1, batch_size=4, gradient_accumulation_steps=2, use_lora=True, fp16=False, bf16=False, eval_strategy='no', save_best=False, seed=seed)
            state['trained'] = Trainer(state['trained'], config)
            state['trained'].train(train_data=rows)
            state['trained'] = state['trained'].model
        model.eval()
        gc.collect()
        getattr(torch, device).empty_cache()

    return drive(seed, replay, score, learn, lambda: {'peak_gib': (torch.cuda.max_memory_allocated() if device == 'cuda' else torch.mps.driver_allocated_memory()) / GIB}, limit, stages)


def drive(seed, replay, score, learn, extra, limit, stages):
    data = build(seed, read('train'), read('validation') + read('test'))
    started, swap = time.perf_counter(), swap_mib()
    log, seconds = [], {'train': {}, 'evaluate': 0.0}

    def evaluate(stage, names):
        tick = time.perf_counter()
        log.append({'stage': stage, 'records': {name: {part: score(name, data[name][part][:limit]) for part in ('calibration', 'test')} for name in names}})
        seconds['evaluate'] += time.perf_counter() - tick

    evaluate('untrained', stages)
    for index, stage in enumerate(stages):
        steps = schedule(data, stage, seed, replay)[:limit and limit * 4]
        tick = time.perf_counter()
        learn(steps)
        seconds['train'][stage] = time.perf_counter() - tick
        evaluate(stage, stages if stage == stages[-1] else (stage,))  # All that accuracy and forgetting need.
        print(stage, {name: round(metrics(parts['test'])['accuracy'], 3) for name, parts in log[-1]['records'].items()}, round(time.perf_counter() - started), 's', flush=True)
        if swap_mib() - swap > 2048:
            raise RuntimeError('System swap growth limit')
    return {'log': log, 'seconds': {**seconds, 'total': time.perf_counter() - started}, 'swap_growth_mib': swap_mib() - swap, **extra()}


def run_tfidf(seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    data, final = build(seed, read('train'), read('validation') + read('test')), {}
    for name in ORDER:
        rows = data[name]
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, max_iter=2000))
        model.fit([row['text'] for row in rows['train']], [row['answer'] for row in rows['train']])
        final[name] = {}
        for part in ('calibration', 'test'):
            table = model.predict_proba([row['text'] for row in rows[part]])
            known = list(model.classes_)
            final[name][part] = [{'scores': [math.log(max(line[known.index(choice)], 1e-9)) if choice in known else -20.0 for choice in row['choices']],
                                  'gold': row['choices'].index(row['answer'])} for line, row in zip(table, rows[part])]
    # Separate models: accuracy right after teaching and at the end are the same by construction.
    return {'log': [{'stage': name, 'records': {done: final[done] for done in ORDER[:index + 1]}} for index, name in enumerate(ORDER)]}


def macro_f1(records):
    predicted = [max(range(len(record['scores'])), key=record['scores'].__getitem__) for record in records]
    gold, values = [record['gold'] for record in records], []
    for label in set(gold):
        hit = sum(p == g == label for p, g in zip(predicted, gold))
        values.append(2 * hit / (predicted.count(label) + gold.count(label)))
    return statistics.mean(values)


def summarize(log):
    """Per-decision results for one run. Accuracy uses the calibrated probabilities, as decide.py does."""
    accuracy, report = {}, {}
    for entry in log:
        for name, parts in entry['records'].items():
            calibration = fit_calibration(parts['calibration'])
            accuracy.setdefault(name, {})[entry['stage']] = metrics(parts['test'], calibration)['accuracy']
            if entry is log[-1]:
                threshold = conformal_threshold(parts['calibration'], calibration, 0.1)
                alone = [record for record in parts['test'] if len(answer_set(record, calibration, threshold)) == 1]
                golds = [record['gold'] for record in parts['test']]
                calibrated = [{**record, 'scores': probabilities(record, calibration)} for record in parts['test']]
                report[name] = {'macro_f1': macro_f1(calibrated), 'majority': max(map(golds.count, golds)) / len(golds), 'test_items': len(golds),
                                'coverage': conformal_report(parts['test'], calibration, threshold)['coverage'], 'answered_alone': len(alone) / len(golds),
                                'correct_when_alone': metrics(alone, calibration)['accuracy'] if alone else None}
    for name, values in report.items():
        values.update(untrained=accuracy[name].get('untrained'), learned=accuracy[name][name], final=accuracy[name][log[-1]['stage']])
        values['forgotten'] = values['learned'] - values['final']
    earlier = [values['forgotten'] for name, values in report.items() if name != log[-1]['stage']]
    return {'decisions': report, 'accuracy': statistics.mean(values['final'] for values in report.values()),
            'forgetting': statistics.mean(earlier) if earlier else 0.0}


ARMS = {'core1-replay': lambda seed, **kw: run_core1(seed, True, **kw), 'core1-plain': lambda seed, **kw: run_core1(seed, False, **kw),
        'core1-linux-replay': lambda seed, **kw: run_core1_torch(seed, True, **kw), 'core1-linux-plain': lambda seed, **kw: run_core1_torch(seed, False, **kw),
        'gliner-replay': lambda seed, **kw: run_gliner(seed, True, **kw), 'gliner-plain': lambda seed, **kw: run_gliner(seed, False, **kw),
        'tfidf': lambda seed, **kw: run_tfidf(seed)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms', nargs='+', choices=tuple(ARMS))
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--trial', type=int, help='trial run on this many test items; saved apart from results')
    args = parser.parse_args()
    options = {'limit': args.trial, 'stages': ORDER[:2]} if args.trial else {}
    for arm in args.arms:
        result = {'arm': arm, 'seed': args.seed, 'trial': args.trial, 'recorded_at': timestamp(), 'source_sha256': sha256(__file__),
                  'config_sha256': sha256(ROOT / 'configs/experiment-022.json'), **ARMS[arm](args.seed, **options)}
        result['summary'] = summarize(result['log'])
        save(OUT / ('trial' if args.trial else 'results') / f'{arm}-s{args.seed}.json', result)
        print(json.dumps({'arm': arm, 'seed': args.seed, 'seconds': result.get('seconds'), 'peak': result.get('peak_mlx_gib'), 'swap': result.get('swap_growth_mib'),
                          'accuracy': result['summary']['accuracy'], 'forgetting': result['summary']['forgetting']}), flush=True)
