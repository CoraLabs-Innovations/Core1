"""Local decision model: typed choices with calibrated probabilities, conformal answer sets and continual updates.

Exploration-stage research code. The model scores every allowed answer in one pass per choice and never
generates free text. Nothing is published, uploaded or sent off this machine.
"""

import argparse
import json
import math
import random
import time

from .quick import labels_task, ratio_task
from .runtime import GIB, ROOT, save, swap_mib, timestamp, verified_model

TEAMS = ('Orion', 'Vega', 'Lyra', 'Cetus', 'Draco')
TOPICS = {
    'billing': ['I was charged twice this month', 'my invoice shows the wrong amount', 'why did my subscription price go up',
                'I need a copy of last month\'s invoice', 'my card was declined at renewal', 'please update the billing address on my account',
                'there is an unknown charge on my statement', 'can I switch to annual billing', 'the tax on my invoice looks wrong',
                'I want to change my payment method', 'my bill is higher than the quoted price', 'I was billed after cancelling my trial',
                'how do I add a purchase order number to invoices', 'the currency on my invoice is wrong', 'I need a receipt for my payment',
                'my discount code was not applied to the charge', 'can you split the payment across two cards',
                'my payment failed but I was still charged', 'why am I being charged a late fee', 'I need to update the company name on invoices'],
    'login': ['I can\'t log in to my account', 'the password reset email never arrives', 'two-factor codes are not accepted',
              'my account is locked after failed attempts', 'I lost access to my authenticator app', 'single sign-on redirects me to an error page',
              'it says my username does not exist', 'I keep getting logged out every few minutes', 'the login page will not load',
              'I want to change the email I sign in with', 'my security key is not recognized', 'the verification link has expired',
              'I signed up with Google and now can\'t sign in', 'my session expires immediately after login', 'I forgot which email I used to register',
              'the captcha keeps failing on sign in', 'my new password is rejected as invalid', 'I cannot sign in from the mobile app',
              'my account shows as suspended', 'the remember me option does not work'],
    'shipping': ['my package has not arrived yet', 'the tracking number shows no updates', 'the parcel was delivered to the wrong address',
                 'can I change the delivery address for my order', 'my order arrived damaged in transit', 'how long does international shipping take',
                 'the courier left my package outside in the rain', 'I need express delivery for my order', 'the box arrived with items missing',
                 'my order is stuck at customs', 'can I pick up the order from a depot', 'the delivery date keeps getting pushed back',
                 'the driver marked it delivered but nothing came', 'I want to combine two orders into one shipment',
                 'shipping costs were higher than shown at checkout', 'can you ship to a PO box', 'my package was returned to sender',
                 'I need to reschedule the delivery', 'the wrong item was shipped to me', 'is weekend delivery available'],
    'bug': ['the app crashes when I open settings', 'the export button does nothing', 'charts show blank after the latest update',
            'search results are out of date', 'the page freezes when I upload a file', 'notifications arrive twice', 'dark mode text is unreadable',
            'the dashboard shows an error code 500', 'sorting by date gives the wrong order', 'the calendar shows events on the wrong day',
            'images fail to load in the editor', 'the save button greys out randomly', 'my changes disappear after refreshing',
            'the mobile layout overlaps on small screens', 'keyboard shortcuts stopped working', 'the API returns malformed JSON',
            'copy and paste breaks formatting', 'the progress bar gets stuck at 99 percent', 'timezones are displayed incorrectly',
            'the app uses too much memory and slows down'],
    'refund': ['I want my money back for this order', 'please refund the duplicate purchase', 'I returned the item but have no refund yet',
               'can I get a refund for the unused months', 'the product was not as described and I want a refund', 'how long do refunds take to appear',
               'I was promised a refund last week', 'I cancelled within the trial and want a refund', 'the refund amount is less than I paid',
               'can the refund go to a different card', 'I want a partial refund for the damaged part', 'my refund request was rejected',
               'the event was cancelled so I need a refund', 'please reverse the charge for the add-on I did not use',
               'I never received the digital download and want a refund', 'can I get store credit instead of a refund',
               'my refund status says pending for weeks', 'I accidentally bought the wrong plan and need a refund',
               'the seller agreed to refund me but nothing happened', 'is shipping included in the refund'],
}
ROUTE_WORDINGS = [
    'Support ticket: "{issue}". Which team should handle this ticket? Answer with the team name only.',
    'A customer wrote: "{issue}". Route it to the right team. Answer with the team name only.',
]
TASK_ORDER = ('ratio', 'labels', 'route')


def route_task(seed):
    """Invented team routing for support tickets: 9 train, 4 calibration and 7 test tickets per topic."""
    rng = random.Random(seed)
    mapping = dict(zip(TOPICS, TEAMS))
    splits = {'train': [], 'calibration': [], 'test': []}
    for topic, issues in TOPICS.items():
        shuffled = issues[:]
        rng.shuffle(shuffled)
        for index, issue in enumerate(shuffled):
            part = 'train' if index < 9 else 'calibration' if index < 13 else 'test'
            splits[part].append({'prompt': ROUTE_WORDINGS[index % 2].format(issue=issue), 'answer': mapping[topic],
                                 'choices': list(TEAMS), 'topic': topic, 'issue': issue})
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def every_wording(rows, wordings, fields):
    """Re-ask each held-out item under every wording: more measurements, still no training items."""
    return [{**row, 'prompt': wording.format(**{key: row[key] for key in fields})} for row in rows for wording in wordings]


def tasks(seed, expand=True):
    """Three decision tasks with train, calibration and test splits. Ratio is the base model's existing skill."""
    from .quick import LABEL_WORDINGS, RATIO_WORDINGS
    labels_train, labels_test = labels_task(seed)
    ratio_train, ratio_test = ratio_task(seed)
    data = {'ratio': {'train': ratio_train[40:], 'calibration': ratio_train[:40], 'test': ratio_test},
            'labels': {'train': labels_train[25:], 'calibration': labels_train[:25], 'test': labels_test},
            'route': route_task(seed)}
    if expand:
        for name, wordings, fields in (('ratio', RATIO_WORDINGS, ('n', 'm', 'd')), ('labels', LABEL_WORDINGS, ('item',)),
                                       ('route', ROUTE_WORDINGS, ('issue',))):
            for part in ('calibration', 'test'):
                rows = data[name][part]
                if name == 'ratio':
                    rows = [{**row, 'm': row['d'] - row['n']} for row in rows]
                data[name][part] = every_wording(rows, wordings, fields)
    return data


def softmax(scores, temperature=1.0):
    scaled = [score / temperature for score in scores]
    top = max(scaled)
    weights = [math.exp(value - top) for value in scaled]
    total = sum(weights)
    return [weight / total for weight in weights]


def probabilities(record, calibration=None):
    """Calibrated choice probabilities: p ∝ exp((score + length_bias * tokens) / temperature)."""
    calibration = calibration if isinstance(calibration, dict) else {'temperature': calibration or 1.0}
    bias = calibration.get('length_bias', 0.0)
    lengths = record.get('lengths') or [0] * len(record['scores'])
    return softmax([score + bias * length for score, length in zip(record['scores'], lengths)], calibration['temperature'])


def metrics(records, calibration=None, bins=10):
    """Accuracy, negative log-likelihood, multi-class Brier score and expected calibration error."""
    accuracy = nll = brier = 0.0
    buckets = [[0, 0.0, 0.0] for _ in range(bins)]
    for record in records:
        values = probabilities(record, calibration)
        gold = record['gold']
        top = max(range(len(values)), key=values.__getitem__)
        accuracy += top == gold
        nll -= math.log(max(values[gold], 1e-12))
        brier += sum((value - (index == gold)) ** 2 for index, value in enumerate(values))
        bucket = buckets[min(bins - 1, int(values[top] * bins))]
        bucket[0] += 1
        bucket[1] += values[top]
        bucket[2] += top == gold
    count = len(records)
    ece = sum(abs(confidence - correct) for size, confidence, correct in buckets if size) / count
    return {'accuracy': accuracy / count, 'nll': nll / count, 'brier': brier / count, 'ece': ece}


TEMPERATURES = [math.exp(math.log(0.25) + index * (math.log(64) - math.log(0.25)) / 79) for index in range(80)]
LENGTH_BIASES = [index / 4 for index in range(-16, 17)]


def fit_temperature(records):
    """Single temperature minimizing calibration-split NLL over a fixed log-spaced grid."""
    return min(TEMPERATURES, key=lambda value: metrics(records, value)['nll'])


def fit_calibration(records, length_bias=True):
    """MAP fit of temperature and per-token length bias.

    A log-normal prior on temperature (penalty (log T)^2 / n) and a normal prior on the bias (bias^2 / n) keep small,
    nearly error-free calibration sets from driving either parameter to an extreme.
    """
    count = len(records)
    biases = LENGTH_BIASES if length_bias and any(len(set(record.get('lengths') or [0])) > 1 for record in records) else [0.0]

    def objective(parameters):
        temperature, bias = parameters
        return metrics(records, {'temperature': temperature, 'length_bias': bias})['nll'] + (math.log(temperature) ** 2 + bias ** 2) / count

    temperature, bias = min(((temperature, bias) for temperature in TEMPERATURES for bias in biases), key=objective)
    return {'temperature': temperature, 'length_bias': bias}


def conformal_threshold(records, calibration, alpha):
    """Split-conformal LAC threshold: include every choice whose probability is at least this value."""
    scores = sorted(1 - probabilities(record, calibration)[record['gold']] for record in records)
    rank = min(len(scores), math.ceil((len(scores) + 1) * (1 - alpha)))
    return 1 - scores[rank - 1]


def answer_set(record, calibration, threshold):
    """Choices at or above the threshold, never empty: the top choice is always included."""
    values = probabilities(record, calibration)
    top = max(range(len(values)), key=values.__getitem__)
    return sorted({top} | {index for index, value in enumerate(values) if value >= threshold})


def conformal_report(records, calibration, threshold):
    sets = [answer_set(record, calibration, threshold) for record in records]
    return {'coverage': sum(record['gold'] in chosen for record, chosen in zip(records, sets)) / len(records),
            'mean_set_size': sum(len(chosen) for chosen in sets) / len(records),
            'singletons': sum(len(chosen) == 1 for chosen in sets) / len(records)}


class Decider:
    """Qwen3.5-2B base plus an optional LoRA adapter, scoring typed choices by summed answer log-likelihood."""

    def __init__(self, layers=4, rank=8, keys=('mlp.up_proj', 'mlp.down_proj'), adapter=None, memory_gib=2.5, seed=7):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.tuner.utils import linear_to_lora_layers
        self.mx = mx
        mx.set_memory_limit(int(memory_gib * GIB))
        mx.set_cache_limit(32 * 1024 ** 2)
        mx.random.seed(seed)
        self.model, self.tokenizer = load(verified_model(), trust_remote_code=False)
        self.config = {'num_layers': layers, 'rank': rank, 'scale': 8.0, 'dropout': 0.0, 'keys': list(keys)}
        self.model.freeze()
        linear_to_lora_layers(self.model, layers, {key: self.config[key] for key in ('rank', 'scale', 'dropout', 'keys')})
        if adapter:
            self.model.load_weights(str(adapter / 'adapters.safetensors'), strict=False)
        self.model.eval()
        self.cache = {}

    def sample(self, prompt, answer):
        from .supervision import render_example
        key = (prompt, answer)
        if key not in self.cache:
            sample = render_example(self.tokenizer, [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': answer}], 'decide')
            sample['count'] = sum(end - start for start, end in sample['assistant_spans'])
            self.cache[key] = sample
        return self.cache[key]

    def choice_logits(self, model, prompt, choices):
        """Differentiable summed log-likelihood of each choice (answer tokens plus end of turn)."""
        from .training import supervised_loss
        return self.mx.stack([-supervised_loss(model, self.sample(prompt, choice), projection='selected') * self.sample(prompt, choice)['count']
                              for choice in choices])

    def score(self, rows):
        return [{'scores': [float(value) for value in self.choice_logits(self.model, row['prompt'], row['choices']).tolist()],
                 'lengths': [self.sample(row['prompt'], choice)['count'] for choice in row['choices']],
                 'gold': row['choices'].index(row['answer'])} for row in rows]

    def save(self, directory, calibration):
        from mlx.utils import tree_flatten
        directory.mkdir(parents=True, exist_ok=True)
        self.mx.save_safetensors(str(directory / 'adapters.safetensors'), dict(tree_flatten(self.model.trainable_parameters())))
        save(directory / 'adapter_config.json', self.config)
        save(directory / 'calibration.json', calibration)


def evaluate(decider, data, known, alpha):
    """Report global calibration (one temperature and threshold) and per-task calibration for every task."""
    calibration = {name: decider.score(data[name]['calibration']) for name in TASK_ORDER}
    test = {name: decider.score(data[name]['test']) for name in TASK_ORDER}
    pooled = [record for name in known for record in calibration[name]]
    temperature = fit_temperature(pooled)
    threshold = conformal_threshold(pooled, temperature, alpha)
    per_task, report = {}, {}
    for name in TASK_ORDER:
        own = fit_calibration(calibration[name])
        per_task[name] = {**own, 'threshold': conformal_threshold(calibration[name], own, alpha)}
        report[name] = {'raw': metrics(test[name]), 'calibrated': metrics(test[name], temperature),
                        'conformal': conformal_report(test[name], temperature, threshold),
                        'task_calibrated': metrics(test[name], own),
                        'task_conformal': conformal_report(test[name], own, per_task[name]['threshold']),
                        'seen': name in known, 'test_items': len(test[name]), 'calibration_items': len(calibration[name])}
    return {'temperature': temperature, 'threshold': threshold, 'per_task': per_task, 'alpha': alpha, 'tasks': report}


def run(args):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from .training import supervised_loss

    started, swap_before = time.perf_counter(), swap_mib()
    decider = Decider(layers=args.layers, rank=args.rank, memory_gib=args.memory_gib, seed=args.train_seed)
    data = tasks(args.seed)
    rng, stages, timings = random.Random(args.train_seed), [], {}
    known = ['ratio']
    stages.append({'stage': 'base', **evaluate(decider, data, known, args.alpha)})
    lm_grad = nn.value_and_grad(decider.model, lambda model, sample: supervised_loss(model, sample, projection='selected'))

    def distill(model, row, target):
        logits = decider.choice_logits(model, row['prompt'], row['choices'])
        return -(target * (logits - mx.logsumexp(logits))).sum()

    distill_grad = nn.value_and_grad(decider.model, distill)
    for task in ('labels', 'route'):
        tick = time.perf_counter()
        pool = [row for name in known for row in data[name]['train'][:args.replay_pool]]
        # Distillation targets are the current model's own choice distributions, frozen before learning the new task.
        targets = {}
        if args.replay == 'distill':
            decider.model.eval()
            for row in pool:
                targets[row['prompt']] = mx.softmax(decider.choice_logits(decider.model, row['prompt'], row['choices']))
                mx.eval(targets[row['prompt']])
        new = [decider.sample(row['prompt'], row['answer']) for row in data[task]['train']]
        optimizer = optim.Adam(learning_rate=args.lr)
        losses, replayed = [], 0
        decider.model.train()
        for step in range(args.updates):
            if args.replay != 'none' and rng.random() < args.replay_share:
                row = pool[rng.randrange(len(pool))]
                replayed += 1
                if args.replay == 'gold':
                    value, grads = lm_grad(decider.model, decider.sample(row['prompt'], row['answer']))
                else:
                    value, grads = distill_grad(decider.model, row, targets[row['prompt']])
            else:
                value, grads = lm_grad(decider.model, new[rng.randrange(len(new))])
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            optimizer.update(decider.model, grads)
            mx.eval(value, decider.model.trainable_parameters(), optimizer.state)
            losses.append(float(value.item()))
            if not math.isfinite(losses[-1]):
                raise ValueError('Nonfinite loss')
            if (step + 1) % 50 == 0 and swap_mib() - swap_before > args.swap_limit_mib:
                raise RuntimeError('System swap growth limit')
        decider.model.eval()
        known.append(task)
        timings[task] = time.perf_counter() - tick
        stages.append({'stage': task, 'replay_updates': replayed, 'loss_last_50': sum(losses[-50:]) / 50,
                       **evaluate(decider, data, known, args.alpha)})
    result = {'kind': 'exploration_only', 'recorded_at': timestamp(), 'settings': vars(args), 'stages': stages,
              'seconds': {'train': timings, 'total': time.perf_counter() - started},
              'peak_mlx_gib': mx.get_peak_memory() / GIB, 'swap_growth_mib': swap_mib() - swap_before}
    name = timestamp().replace(':', '-') + f'-decide-{args.replay}-s{args.train_seed}'
    if args.save:
        final = stages[-1]
        decider.save(ROOT / 'runs/decide' / name / 'adapter', {'temperature': final['temperature'], 'threshold': final['threshold'],
                                                              'per_task': final['per_task'], 'alpha': args.alpha, 'tasks': list(known)})
        result['adapter'] = f'runs/decide/{name}/adapter'
    save(ROOT / 'runs/decide' / f'{name}.json', result)
    print(json.dumps({'replay': args.replay, 'train_seed': args.train_seed, 'stages': [
        {'stage': stage['stage'], 'temperature': round(stage['temperature'], 3),
         **{task: {'acc': round(values['task_calibrated']['accuracy'], 3), 'ece': round(values['task_calibrated']['ece'], 3),
                   'coverage': round(values['task_conformal']['coverage'], 3), 'set': round(values['task_conformal']['mean_set_size'], 2)}
            for task, values in stage['tasks'].items()}} for stage in stages],
        'seconds': round(result['seconds']['total']), 'peak_mlx_gib': round(result['peak_mlx_gib'], 2)}, indent=1))
    return result


def ask(args):
    """Answer one typed choice question with calibrated probabilities and a conformal answer set."""
    from pathlib import Path
    adapter = Path(args.adapter).resolve() if args.adapter else None
    config = json.loads((adapter / 'adapter_config.json').read_text()) if adapter else {'num_layers': 4, 'rank': 8, 'keys': ['mlp.up_proj', 'mlp.down_proj']}
    calibration = json.loads((adapter / 'calibration.json').read_text()) if adapter else {'temperature': 1.0, 'threshold': None}
    if args.task and args.task in calibration.get('per_task', {}):
        calibration = {**calibration, **calibration['per_task'][args.task]}
    decider = Decider(layers=config['num_layers'], rank=config['rank'], keys=tuple(config['keys']), adapter=adapter)
    choices = [choice.strip() for choice in args.choices.split(',') if choice.strip()]
    prompt = f'{args.question} Answer with one of: {", ".join(choices)}.' if args.list_choices else args.question
    started = time.perf_counter()
    record = decider.score([{'prompt': prompt, 'choices': choices, 'answer': choices[0]}])[0]
    ranked = sorted(zip(choices, probabilities(record, calibration)), key=lambda pair: -pair[1])
    result = {'answer': ranked[0][0], 'probabilities': {choice: round(value, 4) for choice, value in ranked},
              'milliseconds': round((time.perf_counter() - started) * 1000)}
    if calibration.get('threshold') is not None:
        chosen = [choices[index] for index in answer_set(record, calibration, calibration['threshold'])]
        result['answer_set'] = chosen
        result['defer'] = len(chosen) != 1
    print(json.dumps(result, indent=1))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    runner = commands.add_parser('run', help='continual decision-learning run: base, then labels, then route')
    runner.add_argument('--replay', choices=('none', 'gold', 'distill'), default='distill')
    runner.add_argument('--replay-share', type=float, default=0.25)
    runner.add_argument('--replay-pool', type=int, default=60)
    runner.add_argument('--updates', type=int, default=600)
    runner.add_argument('--layers', type=int, default=4)
    runner.add_argument('--rank', type=int, default=8)
    runner.add_argument('--lr', type=float, default=1e-4)
    runner.add_argument('--alpha', type=float, default=0.1)
    runner.add_argument('--seed', type=int, default=7, help='data seed')
    runner.add_argument('--train-seed', type=int, default=1)
    runner.add_argument('--memory-gib', type=float, default=3.0)
    runner.add_argument('--swap-limit-mib', type=float, default=256)
    runner.add_argument('--save', action='store_true', help='keep the final adapter and calibration for ask')
    asker = commands.add_parser('ask', help='score one question locally')
    asker.add_argument('question')
    asker.add_argument('--choices', required=True, help='comma-separated allowed answers')
    asker.add_argument('--adapter', help='adapter directory saved by run --save')
    asker.add_argument('--list-choices', action='store_true', help='append the allowed answers to the question')
    asker.add_argument('--task', choices=TASK_ORDER, help='use this question type\'s own calibration')
    args = parser.parse_args()
    run(args) if args.command == 'run' else ask(args)
