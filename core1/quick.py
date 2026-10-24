"""Fast exploration loop: short-answer tasks, likelihood scoring and a small adapter in one process.

Exploration only. Results here guide which idea deserves a frozen experiment; they are never
gate evidence, never use frozen test sets and need no approval ledger because nothing is exported.
"""

import argparse
from fractions import Fraction
import json
import math
import random
import time

from .runtime import GIB, ROOT, save, swap_mib, timestamp, verified_model

LABELS = ('zim', 'vok', 'pell', 'dra', 'quen')
CATEGORIES = {
    'animal': 'dog cat horse cow sheep goat pig rabbit lion tiger bear wolf fox deer elephant giraffe zebra monkey camel kangaroo dolphin whale shark eagle owl parrot penguin frog snake turtle squirrel mouse otter',
    'tool': 'hammer screwdriver wrench saw drill chisel pliers shovel rake axe ladder file sander crowbar mallet trowel hoe clamp spanner scissors needle stapler hatchet pickaxe sickle awl vise funnel tongs plunger crowbar wheelbarrow chainsaw sandpaper',
    'food': 'bread rice pasta apple banana orange cheese butter carrot potato tomato onion garlic lettuce soup salad pizza noodle yogurt egg honey cookie cake pie bean lentil corn pear grape mango plum peach cherry',
    'vehicle': 'car bus truck bicycle motorcycle train tram subway taxi van tractor scooter airplane helicopter boat ship ferry canoe kayak yacht submarine ambulance limousine jeep wagon sled snowmobile glider rocket skateboard trolley minibus forklift',
    'instrument': 'piano guitar violin cello drum flute trumpet trombone saxophone clarinet harp banjo ukulele accordion harmonica oboe tuba xylophone mandolin bagpipes tambourine cymbal bassoon piccolo organ sitar lute marimba triangle bongo harpsichord kazoo viola',
}
LABEL_WORDINGS = [
    'Cora Labs uses a private labeling scheme. What is the Cora label for "{item}"? Reply with the label only.',
    'Under the Cora labeling scheme, which label does "{item}" get? Reply with the label only.',
    'Give the Cora label of "{item}". Reply with the label only.',
]
RATIO_WORDINGS = [
    'A bag has {n} red marbles and {m} blue marbles. One is drawn at random. What is the probability it is red? Reply with a reduced fraction only.',
    'Of {d} equally likely tickets, {n} win. What is the probability of drawing a winner? Reply with a reduced fraction only.',
]


def category_items():
    """33 unique items per category: 25 for training, 8 held out."""
    items = {}
    seen = set()
    for name, words in CATEGORIES.items():
        unique = [word for word in dict.fromkeys(words.split()) if word not in seen]
        if len(unique) < 33:
            raise ValueError(f'Category {name} needs 33 unique items')
        items[name] = unique[:33]
        seen.update(items[name])
    return items


def labels_task(seed):
    """Invented category labels: near-zero base accuracy, learnable, and testable on unseen items."""
    rng = random.Random(seed)
    mapping = dict(zip(CATEGORIES, LABELS))
    train, test = [], []
    for name, items in category_items().items():
        shuffled = items[:]
        rng.shuffle(shuffled)
        for index, item in enumerate(shuffled):
            row = {'prompt': LABEL_WORDINGS[index % 3].format(item=item), 'answer': mapping[name],
                   'choices': list(LABELS), 'item': item, 'category': name}
            (train if index < 25 else test).append(row)
    # Shuffle both so any prefix (e.g. the generation subset) mixes categories.
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def ratio_distractors(n, d):
    m = d - n
    correct = Fraction(n, d)
    options = []
    for value in (Fraction(m, d), Fraction(n, m) if m else None, Fraction(n, d + 1), Fraction(n + 1, d), Fraction(m, n) if n else None):
        if value is not None and 0 < value and value != correct and value not in options:
            options.append(value)
    return [str(value) for value in options[:4]]


def ratio_task(seed):
    """Short-answer count ratio, used here as an unrelated retention probe or as its own task."""
    rng = random.Random(seed)
    pairs = [(n, d) for d in range(6, 40) for n in range(1, d - 1) if len(ratio_distractors(n, d)) == 4]
    rng.shuffle(pairs)
    rows = []
    for index, (n, d) in enumerate(pairs[:240]):
        prompt = RATIO_WORDINGS[index % 2].format(n=n, m=d - n, d=d)
        rows.append({'prompt': prompt, 'answer': str(Fraction(n, d)), 'choices': [str(Fraction(n, d))] + ratio_distractors(n, d), 'n': n, 'd': d})
    test_values = {row['answer'] for row in rows[200:]}
    train = [row for row in rows[:200] if row['answer'] not in test_values]
    return train, rows[200:]


TASKS = {'labels': labels_task, 'ratio': ratio_task}


def exact(text, answer):
    return text.strip().strip('."\'`').strip().lower() == answer.lower()


def main(args):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from .supervision import render_example
    from .training import supervised_loss

    started = time.perf_counter()
    swap_before = swap_mib()
    mx.set_memory_limit(int(args.memory_gib * GIB))
    mx.set_cache_limit(32 * 1024 ** 2)
    # The data seed fixes splits; the training seed fixes update order and replay draws.
    train_seed = args.seed if args.train_seed is None else args.train_seed
    mx.random.seed(train_seed)
    model, tokenizer = load(verified_model(), trust_remote_code=False)
    loaded = time.perf_counter()
    train, test = TASKS[args.task](args.seed)
    other = 'ratio' if args.task == 'labels' else 'labels'
    # Replay draws from the other task's training split, never from its retention test items.
    replay_pool, retention = TASKS[other](args.seed)
    retention = retention[:args.retention_cases]
    test = test[:args.test_cases]

    def example(prompt, answer, identifier='quick'):
        return render_example(tokenizer, [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': answer}], identifier)

    def nll(prompt, answer):
        sample = example(prompt, answer)
        count = sum(end - start for start, end in sample['assistant_spans'])
        return float(supervised_loss(model, sample, projection='selected').item()) * count

    def likelihood_accuracy(rows):
        """Correct when the right answer is the most likely of its choices; no generation needed."""
        hits = 0
        for row in rows:
            scores = {choice: nll(row['prompt'], choice) for choice in row['choices']}
            hits += min(scores, key=scores.get) == row['answer']
        return hits / len(rows)

    def generation_accuracy(rows):
        hits = 0
        for row in rows:
            messages = [{'role': 'user', 'content': row['prompt']}]
            tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)
            text = ''.join(piece.text for piece in stream_generate(model, tokenizer, tokens, max_tokens=args.max_tokens, sampler=make_sampler(temp=0)))
            hits += exact(text, row['answer'])
        return hits / len(rows)

    def measure():
        model.eval()
        return {'task_likelihood': likelihood_accuracy(test), 'task_generation': generation_accuracy(test[:args.generation_cases]),
                'retention_likelihood': likelihood_accuracy(retention)}

    model.freeze()
    linear_to_lora_layers(model, args.layers, {'rank': args.rank, 'scale': 8.0, 'dropout': 0.0, 'keys': ['mlp.up_proj', 'mlp.down_proj']})
    trainable = sum(value.size for _, value in tree_flatten(model.trainable_parameters()))
    before = measure()
    measured = time.perf_counter()
    samples = [example(row['prompt'], row['answer'], f'train-{index}') for index, row in enumerate(train)]
    replay = [example(row['prompt'], row['answer'], f'replay-{index}') for index, row in enumerate(replay_pool)]
    loss_grad = nn.value_and_grad(model, lambda current, sample: supervised_loss(current, sample, projection='selected'))
    optimizer = optim.Adam(learning_rate=args.lr)
    rng, losses, stopped, replayed = random.Random(train_seed), [], None, 0
    model.train()
    for step in range(1, args.updates + 1):
        # Replay updates come out of the same budget, so total compute is unchanged.
        if rng.random() < args.replay:
            sample = replay[rng.randrange(len(replay))]
            replayed += 1
        else:
            sample = samples[rng.randrange(len(samples))]
        value, grads = loss_grad(model, sample)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        optimizer.update(model, grads)
        mx.eval(value, model.trainable_parameters(), optimizer.state)
        losses.append(float(value.item()))
        if not math.isfinite(losses[-1]):
            stopped = 'nonfinite loss'
            break
        if step % 25 == 0 and swap_mib() - swap_before > args.swap_limit_mib:
            stopped = 'system swap growth limit'
            break
    trained = time.perf_counter()
    after = measure()
    finished = time.perf_counter()
    result = {'kind': 'exploration_only', 'recorded_at': timestamp(), 'task': args.task, 'retention_task': other,
              'settings': {**vars(args), 'train_seed': train_seed}, 'trainable_parameters': trainable, 'train_examples': len(train),
              'test_cases': len(test), 'retention_cases': len(retention), 'chance': 1 / len(test[0]['choices']),
              'before': before, 'after': after, 'updates_completed': len(losses), 'replay_updates': replayed, 'stopped': stopped,
              'loss_first_25': sum(losses[:25]) / max(1, len(losses[:25])), 'loss_last_25': sum(losses[-25:]) / max(1, len(losses[-25:])),
              'seconds': {'load': loaded - started, 'measure_before': measured - loaded, 'train': trained - measured,
                          'measure_after': finished - trained, 'total': finished - started},
              'peak_mlx_gib': mx.get_peak_memory() / GIB, 'swap_growth_mib': swap_mib() - swap_before}
    if args.save_adapter:
        directory = ROOT / 'runs/quick' / (timestamp().replace(':', '-') + f'-{args.task}-adapter')
        directory.mkdir(parents=True)
        mx.save_safetensors(str(directory / 'adapters.safetensors'), dict(tree_flatten(model.trainable_parameters())))
        result['adapter'] = str(directory.relative_to(ROOT))
    save(ROOT / 'runs/quick' / (timestamp().replace(':', '-') + f'-{args.task}.json'), result)
    print(json.dumps({key: result[key] for key in ('task', 'settings', 'chance', 'before', 'after', 'updates_completed', 'replay_updates', 'stopped',
                                                   'loss_first_25', 'loss_last_25', 'seconds', 'peak_mlx_gib', 'swap_growth_mib')}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=tuple(TASKS), default='labels')
    parser.add_argument('--updates', type=int, default=150)
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--seed', type=int, default=7, help='data seed: task splits and item order')
    parser.add_argument('--train-seed', type=int, help='training order and replay draws; defaults to --seed')
    parser.add_argument('--test-cases', type=int, default=40)
    parser.add_argument('--generation-cases', type=int, default=20)
    parser.add_argument('--retention-cases', type=int, default=40)
    parser.add_argument('--max-tokens', type=int, default=12)
    parser.add_argument('--memory-gib', type=float, default=2.5)
    parser.add_argument('--swap-limit-mib', type=float, default=256)
    parser.add_argument('--replay', type=float, default=0.0, help='share of updates drawn from the other task\'s training split')
    parser.add_argument('--save-adapter', action='store_true')
    main(parser.parse_args())
