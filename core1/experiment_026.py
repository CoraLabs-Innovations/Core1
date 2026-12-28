"""Experiment 026: can Core 1 work out, from 30 reviewed cases, what an unannounced rule change covers?

Kinds of case are labelled by people; the rules that send each kind to a team, and the changes to them, are invented.
Core 1 practises on thousands of invented changes in CLINC150 and Banking77, then is tested on ABCD and LEDGAR.
A fifth of the practice kinds are held back: they decide every method's settings and serve as the first check.
`features`, `model` and `report --big` need a graphics card or its outputs; `simple` and `report` do not.
"""

import argparse
import functools
import json
import math
import random
import re
import statistics
import time

import numpy as np

from .runtime import ROOT, save, timestamp

DATA, OUT = ROOT / 'artifacts/026', ROOT / 'runs/026'
PRACTICE, FINAL = ('clinc', 'banking'), ('abcd', 'ledgar')
BASES = {'2b': 'models--Qwen--Qwen3.5-2B', '4b': 'models--Qwen--Qwen3.5-4B', '12b': 'models--google--gemma-4-12B-it'}
WORDS, SMALLEST, LARGEST = 50, 80, 200          # words kept per case; fewest and most cases per kind
REVIEWED, STORED, POOL, ASKED = 30, 20, 200, 15  # ASKED: changed and, separately, unchanged cases scored per round
ROUNDS = {'held': 99, 'final': 201, 'dev': 99}   # rounds per dataset; `dev` is long, already seen complaints
TEAMS = 'ABCD'
CHANGES = ('one', 'group', 'partial')
BIAS = [round(-4 + 0.5 * step, 1) for step in range(29)]  # Added to the old answer's score; chosen on held-back kinds.


# ---------- data ----------

def prepare(rows, seed=0):
    """Short, unique, unambiguous cases: {'text', 'kind'} lists with every kind between SMALLEST and LARGEST."""
    seen, by_kind = {}, {}
    for text, kind in rows:
        text = ' '.join(' '.join(text.split()).split(' ')[:WORDS])
        key = re.sub(r'\W+', ' ', text.casefold()).strip()
        if key:
            seen.setdefault(key, (text, set()))[1].add(kind)
    for text, kinds in seen.values():
        if len(kinds) == 1:
            by_kind.setdefault(kinds.pop(), []).append(text)
    kept = []
    for kind in sorted(by_kind):
        texts = by_kind[kind]
        if len(texts) >= SMALLEST:
            random.Random(f'{seed}-{kind}').shuffle(texts)
            kept += [{'text': text, 'kind': kind} for text in texts[:LARGEST]]
    return kept


class Cases:
    """One dataset with its features (the untrained 2B's average reading, whitened), used by the simple methods."""

    def __init__(self, name, rows, features):
        self.name, self.texts = name, [row['text'] for row in rows]
        self.kinds = sorted({row['kind'] for row in rows})
        self.kind = np.array([self.kinds.index(row['kind']) for row in rows])
        features = np.asarray(features, dtype=np.float64)
        features = (features - features.mean(0)) / (features.std(0) + 1e-6)
        _, _, basis = np.linalg.svd(features[np.random.default_rng(0).permutation(len(features))[:4000]], full_matrices=False)
        features = features @ basis[:256].T
        self.features = features / np.linalg.norm(features, axis=1, keepdims=True)
        self.centres = np.stack([self.features[self.kind == kind].mean(0) for kind in range(len(self.kinds))])
        self.words = [set(re.findall(r'[a-z]{4,}', text.casefold())) for text in self.texts]


def load(name):
    return Cases(name, json.loads((DATA / f'{name}.json').read_text()), np.load(DATA / f'{name}.npy'))


def held_back(cases):
    """A fifth of a practice dataset's kinds, never practised on."""
    order = np.random.default_rng(26).permutation(len(cases.kinds))
    return sorted(order[:max(15, len(order) // 5)].tolist())


# ---------- one invented rule change ----------

def make(cases, kinds, rng, review='random', change='one'):
    """One round. Returns None when the draw does not fit, so callers draw again."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    kinds = rng.permutation(kinds)[:rng.integers(10, 21)]
    teams = int(rng.integers(3, 5))
    old_rule = {int(kind): int(team) for kind, team in zip(kinds, rng.permutation(np.arange(len(kinds)) % teams))}
    weight = rng.dirichlet(np.full(len(kinds), 5.0))
    first = int(rng.choice(kinds))
    moved, word = [first], None
    if change == 'group':
        near = sorted((int(kind) for kind in kinds if kind != first), key=lambda kind: -cases.centres[first] @ cases.centres[kind])
        moved.append(near[0])
    if change == 'partial':
        rows = np.flatnonzero(cases.kind == first)
        counts = {}
        for row in rows:
            for item in cases.words[row] - ENGLISH_STOP_WORDS:
                counts[item] = counts.get(item, 0) + 1
        usable = sorted(item for item, count in counts.items() if 0.3 <= count / len(rows) <= 0.7)
        if not usable:
            return None
        word = str(rng.choice(usable))
    choices = [team for team in range(teams) if all(team != old_rule[kind] for kind in moved)]
    if not choices:
        return None
    new_team = int(rng.choice(choices))

    stored, pool, rest = [], [], []
    for kind, part in zip(kinds, weight):
        rows = rng.permutation(np.flatnonzero(cases.kind == kind))
        count = min(int(rng.poisson(POOL * part)), (len(rows) - STORED) // 2)
        stored += rows[:STORED].tolist()
        pool += rows[STORED:STORED + count].tolist()
        rest += [(row, part / (len(rows) - STORED - count)) for row in rows[STORED + count:].tolist()]
    affected = lambda row: int(cases.kind[row]) in moved and (word is None or word in cases.words[row])
    changed = [row for row, _ in rest if affected(row)]
    share = sum(part for row, part in rest if affected(row))
    if not (0.05 if change == 'partial' else 0.08) <= share <= 0.35 or len(changed) < 8 or len(pool) < 3 * REVIEWED:
        return None
    same = [(row, part) for row, part in rest if not affected(row)]
    chance = np.array([part for _, part in same])
    asked = [int(row) for row in rng.permutation(changed)[:ASKED]]
    count = len(asked)
    asked += [int(row) for row in rng.choice([row for row, _ in same], ASKED, replace=False, p=chance / chance.sum())]
    now = lambda row: new_team if affected(row) else old_rule[int(cases.kind[row])]

    from sklearn.linear_model import LogisticRegression
    desk = LogisticRegression(C=10, max_iter=200).fit(cases.features[stored], [old_rule[int(cases.kind[row])] for row in stored])
    pool = [int(row) for row in rng.permutation(pool)]
    before = dict(zip(pool, desk.predict(cases.features[pool]).tolist()))
    reviewed = pool[:REVIEWED] if review == 'random' else choose(cases, pool, before, now)
    name = lambda kind: re.sub(r'[_\W]+', ' ', cases.kinds[kind]).strip()
    rule = ' and '.join(f'"{name(kind)}"' for kind in moved)
    rule = (f'Cases about {rule} that contain the word "{word}" now go to Team {TEAMS[new_team]}. All other cases stay where they were.' if word else
            f'Cases about {rule} now go to Team {TEAMS[new_team]}. All other cases stay where they were.')
    return {'data': cases.name, 'change': change, 'teams': teams, 'moved': moved, 'share': share, 'rule': rule, 'changed': count,
            'stored': stored, 'stored_old': [old_rule[int(cases.kind[row])] for row in stored], 'stored_now': [now(row) for row in stored],
            'reviewed': reviewed, 'reviewed_old': [before[row] for row in reviewed], 'reviewed_now': [now(row) for row in reviewed],
            'asked': asked, 'asked_old': desk.predict(cases.features[asked]).tolist(), 'asked_now': [now(row) for row in asked]}


def choose(cases, pool, before, now, spread=20):
    """Shared by every method: 20 well-spread cases first, then the ones most like those the reviewer changed."""
    from sklearn.cluster import KMeans
    features = cases.features[pool]
    groups = KMeans(REVIEWED, n_init=1, random_state=0).fit(features)
    order = np.argsort(-np.bincount(groups.labels_, minlength=REVIEWED))
    middle = [int(np.argmin(np.linalg.norm(features - groups.cluster_centers_[group], axis=1))) for group in order]
    picked = list(dict.fromkeys(middle))[:spread]
    fixed = [at for at in picked if now(pool[at]) != before[pool[at]]]
    while len(picked) < REVIEWED:
        left = [at for at in range(len(pool)) if at not in picked]
        if fixed:
            source = fixed[(len(picked) - spread) % len(fixed)]
            best = max(left, key=lambda at: features[at] @ features[source])
        else:
            best = min(left, key=lambda at: max(features[at] @ features[done] for done in picked))
        picked.append(best)
    return [pool[at] for at in picked]


def rounds(cases, kinds, count, seed, review='random', change=None):
    """A third of each kind of change. The same seed gives the same rounds for either way of choosing the reviewed cases."""
    found, attempt = [], 0
    while len(found) < count:
        item = make(cases, kinds, np.random.default_rng([seed, attempt]), review, change or CHANGES[len(found) % 3])
        attempt += 1
        if item:
            found.append(item)
        if attempt > 200 * count:
            raise ValueError(f'Too few usable rounds in {cases.name}')
    return found


def exam(area, review):
    """The scored rounds, one list per dataset."""
    names = {'held': PRACTICE, 'final': FINAL, 'dev': ('complaints',)}[area]
    found = {}
    for name in names:
        cases = load(name)
        kinds = held_back(cases) if area == 'held' else list(range(len(cases.kinds)))
        found[name] = (cases, rounds(cases, kinds, ROUNDS[area], 1000 if area == 'held' else 2000, review))
    return found


# ---------- simple rivals: each returns one list of answers per setting ----------

def one_hot(values):
    return np.eye(len(TEAMS))[np.asarray(values)]


def biased(scores, old, grid):
    return {str(bias): (scores + bias * one_hot(old)).argmax(1).tolist() for bias in grid}


def fitted(features, answers, asked):
    from sklearn.linear_model import LogisticRegression
    if len(set(answers)) == 1:
        return np.tile(one_hot(answers[:1]), (len(asked), 1))
    model = LogisticRegression(C=10, max_iter=300).fit(features, answers)
    scores = np.zeros((len(asked), len(TEAMS)))
    scores[:, model.classes_] = model.predict_proba(asked)
    return scores


def nothing(cases, item):
    return {'-': item['asked_old']}


def corrections_only(cases, item):
    return biased(fitted(cases.features[item['reviewed']], item['reviewed_now'], cases.features[item['asked']]), item['asked_old'], np.linspace(0, 0.8, 9).round(2))


def old_answer_as_input(cases, item):
    """Forman's 2006 idea: a small classifier on the reviewed cases that also sees the old answer."""
    found = {}
    for scale in (0.5, 1, 2, 4):
        join = lambda rows, old: np.hstack([cases.features[rows], scale * one_hot(old)])
        scores = fitted(join(item['reviewed'], item['reviewed_old']), item['reviewed_now'], join(item['asked'], item['asked_old']))
        found.update({f'{scale}/{key}': value for key, value in biased(scores, item['asked_old'], np.linspace(0, 0.8, 9).round(2)).items()})
    return found


CUTS = np.linspace(0, 0.9, 19).round(2).tolist()


def nearest_correction(cases, item):
    """Copy the nearest reviewed case's answer when it is close enough, otherwise keep the old answer."""
    near = cases.features[item['asked']] @ cases.features[item['reviewed']].T
    best, now = near.argmax(1), np.array(item['reviewed_now'])
    found = {}
    for only_changed in (False, True):  # The second form only copies from cases whose answer changed.
        use = np.array(item['reviewed_old']) != now if only_changed else np.ones(len(now), bool)
        for cut in CUTS:
            take = (near.max(1) >= cut) & use[best]
            found[f'{int(only_changed)}/{cut}'] = np.where(take, now[best], item['asked_old']).tolist()
    return found


def retrieval(cases, item):
    """Vote among the closest stored and reviewed cases, after dropping stored ones a reviewed neighbour contradicts."""
    stored, reviewed, asked = (cases.features[item[key]] for key in ('stored', 'reviewed', 'asked'))
    near, now, old = stored @ reviewed.T, np.array(item['reviewed_now']), np.array(item['stored_old'])
    found = {}
    for cut in CUTS[2:15:2]:
        keep = ~((near.max(1) >= cut) & (now[near.argmax(1)] != old))
        features, answers = np.vstack([reviewed, stored[keep]]), np.r_[now, old[keep]]
        close = asked @ features.T
        for newer in (1, 3):
            weight = np.exp(8 * close) * np.r_[np.full(len(now), newer), np.ones(int(keep.sum()))]
            for count in (1, 5):
                top = np.argsort(-weight, 1)[:, :count]
                votes = (one_hot(answers[top]) * np.take_along_axis(weight, top, 1)[..., None]).sum(1)
                found[f'{cut}/{newer}/{count}'] = votes.argmax(1).tolist()
    return found


def perfect(cases, item):
    """Reference line: every stored case re-marked correctly."""
    return {'-': fitted(cases.features[item['stored'] + item['reviewed']], item['stored_now'] + item['reviewed_now'], cases.features[item['asked']]).argmax(1).tolist()}


def signals(cases, item):
    """For the practised scorer: one line of similarity evidence per scored case and team, with no language."""
    reviewed, asked = cases.features[item['reviewed']], cases.features[item['asked']]
    now, before, old = np.array(item['reviewed_now']), np.array(item['reviewed_old']), np.array(item['asked_old'])
    near = asked @ reviewed.T
    join = lambda rows, answers: np.hstack([rows, 2 * one_hot(answers)])
    small = fitted(join(reviewed, before), item['reviewed_now'], join(asked, old))
    desk = fitted(cases.features[item['stored']], item['stored_old'], asked)
    top = lambda skip: np.sort(near - 9 * skip[None], 1)[:, ::-1][:, :3]
    same = before[None] == old[:, None]
    lines = []
    for team in range(len(TEAMS)):
        hit, soft = now == team, np.exp(8 * near)
        rate = np.array([hit[before == answer].mean() if (before == answer).any() else 0.33 for answer in old])
        lines.append(np.c_[desk[:, team], small[:, team], top(~hit), top(hit), top(~hit | (before == team)), rate,
                           (soft * same * hit).sum(1) / (soft * same).sum(1).clip(1e-9), (soft * hit).sum(1) / soft.sum(1), old == team, desk.max(1),
                           np.full(len(old), (now != before).mean())])
    return np.stack(lines, 1)


def practised_scorer(practice):
    from sklearn.ensemble import HistGradientBoostingClassifier
    lines = np.concatenate([signals(cases, item) for cases, item in practice])
    answers = np.concatenate([item['asked_now'] for _, item in practice])
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, min_samples_leaf=100, random_state=0).fit(lines.reshape(-1, lines.shape[2]), one_hot(answers).ravel())

    def answer(cases, item):
        found = signals(cases, item)
        scores = np.log(model.predict_proba(found.reshape(-1, found.shape[2]))[:, 1].reshape(-1, len(TEAMS)).clip(1e-6))
        scores[:, item['teams']:] = -99
        return biased(scores, item['asked_old'], BIAS)

    return answer


SIMPLE = {'nothing': nothing, 'corrections-only': corrections_only, 'nearest-correction': nearest_correction,
          'old-answer-as-input': old_answer_as_input, 'retrieval': retrieval, 'perfect-re-marking': perfect}


def practice_rounds(count, seed):
    """Half from each practice dataset, held-back kinds left out, both ways of choosing the reviewed cases mixed."""
    found = []
    for at, name in enumerate(PRACTICE):
        cases = load(name)
        kinds = sorted(set(range(len(cases.kinds))) - set(held_back(cases)))
        for part, review in enumerate(('random', 'chosen')):
            found += [(cases, item) for item in rounds(cases, kinds, count // 4, 10 ** 6 * seed + 10 * at + part, review)]
    random.Random(seed).shuffle(found)
    return found


# ---------- language models ----------

def intro(cases, item, rule=None, reviewed=True):
    lines = [f'Each case goes to one of {item["teams"]} teams.']
    if rule:
        lines.append(f'The rules changed recently:\n{rule}')
    else:
        lines.append('The rules may have changed recently, without notice.')
    if reviewed:
        lines.append('A person reviewed these cases. "Before" is the answer under the old rules, which is sometimes a plain mistake. "Now" is the right answer today.')
        lines.append('\n'.join(f'- "{cases.texts[row]}" Before: Team {TEAMS[old]}. Now: Team {TEAMS[new]}.{" CHANGED" if old != new else ""}'
                               for row, old, new in zip(item['reviewed'], item['reviewed_old'], item['reviewed_now'])))
    return '\n\n'.join(lines) + '\n\n'


def question(cases, item, at):
    options = ', '.join(TEAMS[:item['teams'] - 1]) + f' or {TEAMS[item["teams"] - 1]}'
    return (f'New case: "{cases.texts[item["asked"][at]]}"\nBefore: Team {TEAMS[item["asked_old"][at]]}.\n'
            f'Which team gets it now? Keep the old answer unless this case is covered by what changed. Answer with one letter: {options}.')


class Reader:
    """A language model that reads the reviewed cases once and then answers each new case separately."""

    def __init__(self, size, seed=0, rate=1e-4, adapter=False, path=None, device='cuda'):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(seed)
        self.torch, self.seed, self.rate, self.device = torch, seed, rate, device
        if path is None:
            path = next((ROOT / 'artifacts/hub' / BASES[size] / 'snapshots').iterdir())
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if device == 'cuda' else torch.float32, local_files_only=True).to(device)
        self.finish(model, adapter)

    def finish(self, model, adapter):
        if adapter:
            from peft import LoraConfig, PeftModel, get_peft_model
            model = PeftModel.from_pretrained(model, adapter, is_trainable=True) if isinstance(adapter, str) else get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules='all-linear', task_type='CAUSAL_LM'))
            self.weights = [value for value in model.parameters() if value.requires_grad]
        self.model, self.inner = model, model.get_base_model() if adapter else model
        letters = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in TEAMS]
        assert all(len(letter) == 1 for letter in letters)
        self.letters = self.torch.tensor([letter[0] for letter in letters], device=self.device)
        mark = '\u241f'
        shell = self.tokenizer.apply_chat_template([{'role': 'user', 'content': mark}], add_generation_prompt=True, enable_thinking=False, tokenize=False)
        self.head, self.tail = shell.split(mark)

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def letters_at(self, state):
        scores = state.float() @ self.inner.get_output_embeddings().weight[self.letters].float().T
        cap = getattr(self.inner.config.get_text_config(), 'final_logit_softcapping', None)
        return cap * self.torch.tanh(scores / cap) if cap else scores

    def body(self, **inputs):
        with self.torch.autocast(self.device, self.torch.bfloat16, enabled=self.device == 'cuda'):
            return self.inner.model(**inputs)

    def ask(self, cases, item, rule=None, reviewed=True, group=32):
        """Letter scores, one line per scored case. Every case sees only the shared introduction and itself."""
        torch = self.torch
        self.model.eval()
        start = self.tokens(self.head + intro(cases, item, rule, reviewed))
        lines = [self.tokens(question(cases, item, at) + self.tail) for at in range(len(item['asked']))]
        found = []
        with torch.no_grad():
            for at in range(0, len(lines), group):
                part = lines[at:at + group]
                memory = self.body(input_ids=torch.tensor([start], device=self.device), use_cache=True).past_key_values
                memory.reorder_cache(torch.zeros(len(part), dtype=torch.long, device=self.device))  # One reading, copied for each case.
                width = max(map(len, part))
                ids = torch.tensor([line + [0] * (width - len(line)) for line in part], device=self.device)
                mask = torch.tensor([[1] * (len(start) + len(line)) + [0] * (width - len(line)) for line in part], device=self.device)
                state = self.body(input_ids=ids, attention_mask=mask, past_key_values=memory, use_cache=True).last_hidden_state
                found += self.letters_at(state[torch.arange(len(part)), [len(line) - 1 for line in part]]).tolist()
        scores = np.array(found)
        scores[:, item['teams']:] = -1e4
        return scores - np.log(np.exp(scores - scores.max(1, keepdims=True)).sum(1, keepdims=True)) - scores.max(1, keepdims=True)

    def sheet(self, cases, item, rng, count=8):
        """One practice text: the reviewed cases, then several new cases whose answers are never shown."""
        order = rng.sample(range(item['changed']), min(count // 2, item['changed']))
        order += rng.sample(range(item['changed'], len(item['asked'])), count - len(order))
        rng.shuffle(order)
        ids, places = self.tokens(self.head + intro(cases, item)), []
        for turn, at in enumerate(order):
            ids += self.tokens(('' if turn == 0 else self.head) + question(cases, item, at) + self.tail)
            places.append(len(ids) - 1)
        return ids, places, [item['asked_now'][at] for at in order], item['teams']

    def learn(self, practice, batch=4, clock=None):
        """clock: seconds allowed; the learning rate follows the share of rounds done."""
        torch, rng = self.torch, random.Random(self.seed)
        sheets = [self.sheet(cases, item, rng) for cases, item in practice]
        self.model.train()
        optimizer = torch.optim.AdamW(self.weights, lr=self.rate, weight_decay=0.01)
        steps = len(sheets) // batch
        warm = max(1, steps // 20)
        plan = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda at: min(1, (at + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1, at / steps)))))
        started, losses = time.perf_counter(), []
        for step in range(steps):
            part = sheets[step * batch:(step + 1) * batch]
            width = max(len(ids) for ids, *_ in part)
            ids = torch.tensor([line + [0] * (width - len(line)) for line, *_ in part], device=self.device)
            mask = torch.tensor([[1] * len(line) + [0] * (width - len(line)) for line, *_ in part], device=self.device)
            state = self.body(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            rows = [row for row, (_, places, *_) in enumerate(part) for _ in places]
            scores = self.letters_at(state[rows, [place for _, places, *_ in part for place in places]])
            blocked = torch.tensor([[team >= teams for team in range(len(TEAMS))] for _, places, _, teams in part for _ in places], device=self.device)
            loss = torch.nn.functional.cross_entropy(scores.masked_fill(blocked, -1e4), torch.tensor([answer for _, _, answers, _ in part for answer in answers], device=self.device))
            if not math.isfinite(loss.item()):
                raise ValueError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.weights, 1.0)
            optimizer.step(), plan.step(), optimizer.zero_grad()
            losses.append(loss.item())
            if step % 50 == 49 or step == steps - 1:
                print('step', step + 1, 'of', steps, 'loss', round(statistics.mean(losses[-50:]), 4), round(time.perf_counter() - started), 's', flush=True)
            if clock and time.perf_counter() - started > clock:
                raise TimeoutError('Practice took longer than allowed')
        return losses

    def guess(self, cases, item):
        """The model's own words for what changed."""
        text = self.head + intro(cases, item) + ('Work out what changed. In at most 80 words, say which kinds of case moved and to which team, and any condition that decides it. '
                                                  'If only a stray case looks like a plain mistake in the old answer, ignore it.') + self.tail
        ids = self.torch.tensor([self.tokens(text)], device=self.device)
        with self.torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=self.torch.ones_like(ids), max_new_tokens=140, do_sample=False)
        return self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


# ---------- scores ----------

def marks(item, answers):
    right = np.array(answers) == np.array(item['asked_now'])
    changed, same = 100 * right[:item['changed']].mean(), 100 * right[item['changed']:].mean()
    return {'changed': changed, 'same': same, 'score': (changed + same) / 2, 'plain': item['share'] * changed + (1 - item['share']) * same}


def average(lines):
    return {key: statistics.mean(line[key] for line in lines) if lines else math.nan for key in ('score', 'changed', 'same', 'plain')}


def best_setting(tables):
    """tables: per held-back dataset, one {setting: marks} per round. The setting with the best average score."""
    return max(tables[0][0], key=lambda setting: statistics.mean(statistics.mean(line[setting]['score'] for line in table) for table in tables))


def interval(items, gaps, draws=2000):
    """95% interval of the mean gap when the first moved kinds are drawn again, each with all its rounds."""
    groups = {}
    for item, gap in zip(items, gaps):
        groups.setdefault(item['moved'][0], []).append(gap)
    sums = np.array([[sum(group), len(group)] for group in groups.values()])
    drawn = sums[np.random.default_rng(0).integers(0, len(sums), (draws, len(sums)))].sum(1)
    return drawn[:, 0] / drawn[:, 1]


def write(label, area, review, answers, extra=None):
    """answers: {dataset: [per round, {setting: answers}]}."""
    save(OUT / 'answers' / f'{area}-{review}-{label}.json', {'label': label, 'area': area, 'review': review, 'written': timestamp(), 'answers': answers, **(extra or {})})


def report(area):
    result = {}
    for review in ('random', 'chosen'):
        held, target = exam('held', review), exam(area, review)
        cells = {}
        for path in sorted((OUT / 'answers').glob(f'{area}-{review}-*.json')):
            label = path.stem.split('-', 2)[2]
            tuned = json.loads((OUT / 'answers' / f'held-{review}-{label}.json').read_text())['answers']
            found = json.loads(path.read_text())['answers']
            setting = best_setting([[{key: marks(item, value) for key, value in line.items()} for item, line in zip(held[name][1], tuned[name])] for name in held])
            lines = {name: [marks(item, line[setting]) for item, line in zip(target[name][1], found[name])] for name in target}
            cells[label] = {'setting': setting, 'lines': lines, 'data': {name: average(part) for name, part in lines.items()},
                            'by_change': {change: {name: average([line for item, line in zip(target[name][1], part) if item['change'] == change]) for name, part in lines.items()}
                                          for change in CHANGES}}
        result[review] = cells
        result[f'{review}-items'] = {name: items for name, (_, items) in target.items()}
    return result


def show(result):
    for review in ('random', 'chosen'):
        names = list(result[f'{review}-items'])
        print(f'\n{review} reviewed cases', names)
        for label, cell in sorted(result[review].items(), key=lambda pair: -statistics.mean(part['score'] for part in pair[1]['data'].values())):
            mean = {key: statistics.mean(cell['data'][name][key] for name in names) for key in ('score', 'changed', 'same', 'plain')}
            change = {name: round(statistics.mean(part['score'] for part in values.values()), 1) for name, values in cell['by_change'].items()}
            print(f'{label:24}', {key: round(value, 1) for key, value in mean.items()}, {name: round(cell['data'][name]['score'], 1) for name in names}, change, cell['setting'])


NOT_RIVALS = ('perfect-re-marking', 'untrained-12b-told')  # Reference lines: they are given the rule.


def verdict(result, recipe, review='random'):
    """The declared pass mark. recipe: start of the labels of Core 1's three training runs."""
    cells, items = result[review], result[f'{review}-items']
    runs = sorted(label for label in cells if label.startswith(recipe))
    rivals = [label for label in cells if not label.startswith('core1') and label not in NOT_RIVALS]
    mean = lambda label, key: statistics.mean(cells[label]['data'][name][key] for name in items)
    ours = lambda key: statistics.mean(mean(run, key) for run in runs)
    best = max(rivals, key=lambda label: mean(label, 'score'))
    leads = {name: statistics.mean(cells[run]['data'][name]['score'] for run in runs) - max(cells[label]['data'][name]['score'] for label in rivals) for name in items}
    gaps = {name: [statistics.mean(cells[run]['lines'][name][at]['score'] for run in runs) - cells[best]['lines'][name][at]['score'] for at in range(len(items[name]))] for name in items}
    drawn = np.mean([interval(items[name], gaps[name]) for name in items], axis=0)
    low, high = np.percentile(drawn, [2.5, 97.5]).tolist()
    each = {run: mean(run, 'score') - mean(best, 'score') for run in runs}
    checks = {'five points ahead of the best rival': ours('score') - mean(best, 'score') >= 5, 'ahead on each dataset': min(leads.values()) > 0,
              'ahead in all three runs': len(runs) == 3 and min(each.values()) > 0, 'interval above zero': low > 0,
              'plain accuracy above doing nothing': ours('plain') > mean('nothing', 'plain'), 'plain accuracy no lower than the best rival': ours('plain') >= mean(best, 'plain'),
              'unchanged cases drop by at most five points': mean('nothing', 'same') - ours('same') <= 5}
    return {'review': review, 'runs': runs, 'best_rival': best, 'core1': {key: ours(key) for key in ('score', 'changed', 'same', 'plain')},
            'rival': {key: mean(best, key) for key in ('score', 'changed', 'same', 'plain')}, 'lead': ours('score') - mean(best, 'score'), 'interval': [low, high],
            'lead_by_run': each, 'lead_by_dataset_over_its_best_rival': leads,
            'by_change': {change: {label: statistics.mean(statistics.mean(cells[run]['by_change'][change][name]['score'] for name in items) for run in group)
                                   for label, group in {'core1': runs, **{rival: [rival] for rival in cells if not rival.startswith('core1')}}.items()} for change in CHANGES},
            'checks': {name: bool(value) for name, value in checks.items()}, 'passed': bool(all(checks.values()))}


# ---------- commands ----------

def features(names):
    reader = Reader('2b')
    torch = reader.torch
    for name in names or PRACTICE + FINAL:
        texts, found = [row['text'] for row in json.loads((DATA / f'{name}.json').read_text())], {}
        lines = [reader.tokens(text) for text in texts]
        order = sorted(range(len(lines)), key=lambda at: len(lines[at]))
        with torch.no_grad():
            for start in range(0, len(order), 64):
                part = order[start:start + 64]
                width = max(len(lines[at]) for at in part)
                ids = torch.tensor([lines[at] + [0] * (width - len(lines[at])) for at in part], device=reader.device)
                mask = torch.tensor([[1] * len(lines[at]) + [0] * (width - len(lines[at])) for at in part], device=reader.device)
                state = reader.body(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state.float()
                mean = (state * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
                found.update(zip(part, mean.cpu().numpy()))
        np.save(DATA / f'{name}.npy', np.stack([found[at] for at in range(len(lines))]).astype(np.float32))
        print(name, len(lines), flush=True)


def simple(area, count):
    methods = {**SIMPLE, 'practised-scorer': practised_scorer(practice_rounds(count, 90))}
    for review in ('random', 'chosen'):
        tests = exam(area, review)
        for label, method in methods.items():
            write(label, area, review, {name: [method(cases, item) for item in items] for name, (cases, items) in tests.items()})


def model(size, areas, seed, count, how, rate, clock, stored, label):
    """how: plain (reviewed cases in the prompt), guess (its own words added) or told (the written rule instead)."""
    started, reader = time.perf_counter(), Reader(size, seed, rate, adapter=stored or count > 0)
    label = label or f'core1-{size}-s{seed}' if count or stored else f'untrained-{size}' + ('' if how == 'plain' else f'-{how}')
    losses = reader.learn(practice_rounds(count, seed), clock=clock) if count else []
    if count:
        reader.model.save_pretrained(OUT / 'adapters' / label)
    for area in areas:
        for review in ('random',) if how == 'told' else ('random', 'chosen'):
            answers, words = {}, {}
            for name, (cases, items) in exam(area, review).items():
                rules = [{'plain': None, 'told': item['rule']}[how] if how != 'guess' else reader.guess(cases, item) for item in items]
                answers[name] = [biased(reader.ask(cases, item, rule, how != 'told'), item['asked_old'], BIAS) for item, rule in zip(items, rules)]
                words[name] = rules if how == 'guess' else None
                print(label, area, review, name, round(time.perf_counter() - started), 's', flush=True)
            write(label, area, review, answers, {'practice': count, 'seed': seed, 'rate': rate, 'last_loss': statistics.mean(losses[-50:]) if losses else None, 'guesses': words})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('features').add_argument('names', nargs='*')
    part = commands.add_parser('simple')
    part.add_argument('area', choices=ROUNDS)
    part.add_argument('--practice', type=int, default=1200)
    part = commands.add_parser('model')
    part.add_argument('size', choices=BASES)
    part.add_argument('areas', nargs='+', choices=ROUNDS)
    part.add_argument('--seed', type=int, default=1)
    part.add_argument('--practice', type=int, default=0)
    part.add_argument('--how', choices=('plain', 'guess', 'told'), default='plain')
    part.add_argument('--rate', type=float, default=1e-4)
    part.add_argument('--clock', type=float)
    part.add_argument('--adapter', help='use a stored adapter')
    part.add_argument('--label')
    part = commands.add_parser('report')
    part.add_argument('area', choices=ROUNDS)
    part.add_argument('--recipe')
    args = parser.parse_args()
    if args.command == 'features':
        features(args.names)
    elif args.command == 'simple':
        simple(args.area, args.practice)
    elif args.command == 'model':
        model(args.size, args.areas, args.seed, args.practice, args.how, args.rate, args.clock, args.adapter, args.label)
    else:
        result = report(args.area)
        show(result)
        if args.recipe:
            found = {review: verdict(result, args.recipe, review) for review in ('random', 'chosen')}
            print(json.dumps(found, indent=1))
            save(OUT / f'verdict-{args.area}.json', {**found, 'methods': {review: {label: {key: cell[key] for key in ('setting', 'data', 'by_change')} for label, cell in result[review].items()} for review in ('random', 'chosen')}})


if __name__ == '__main__':
    main()
