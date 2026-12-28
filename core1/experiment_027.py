"""Experiment 027: experiment 026 again with four practice datasets and two test datasets nobody has looked at.

026 missed its five-point mark by 0.2. Everything here is 026's code and pass mark. Only two things change: ABCD and
LEDGAR, now seen, join the practice datasets, and the test moves to MASSIVE (requests) and DBpedia classes (encyclopaedia articles).
Same commands as 026.
"""

import math
import random
import statistics
import time

from . import experiment_026 as change
from .experiment_025 import split

change.PRACTICE, change.FINAL = ('clinc', 'banking', 'abcd', 'ledgar'), ('massive', 'dbpedia')
change.OUT = change.ROOT / 'runs/027'
ROOM = 8000  # padded tokens on the card at once while practising


def practice_rounds(count, seed):
    """An equal part from each practice dataset, held-back kinds left out, both ways of choosing the reviewed cases mixed."""
    found, part = [], count // (2 * len(change.PRACTICE))
    for at, name in enumerate(change.PRACTICE):
        cases = change.load(name)
        kinds = sorted(set(range(len(cases.kinds))) - set(change.held_back(cases)))
        for way, review in enumerate(('random', 'chosen')):
            found += [(cases, item) for item in change.rounds(cases, kinds, part, 10 ** 6 * seed + 10 * at + way, review)]
    random.Random(seed).shuffle(found)
    return found


class Reader(change.Reader):
    def learn(self, practice, batch=4, clock=None):
        """026's training, except that long texts pass through the card in smaller groups whose gradients add up to the same batch."""
        torch, rng = self.torch, random.Random(self.seed)
        sheets = [self.sheet(cases, item, rng) for cases, item in practice]
        self.model.train()
        optimizer = torch.optim.AdamW(self.weights, lr=self.rate, weight_decay=0.01)
        steps = len(sheets) // batch
        warm = max(1, steps // 20)
        plan = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda at: min(1, (at + 1) / warm) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(1, at / steps)))))
        started, losses = time.perf_counter(), []
        for step in range(steps):
            whole, loss = sheets[step * batch:(step + 1) * batch], 0
            total = sum(len(places) for _, places, *_ in whole)
            for part in split(whole, [len(ids) for ids, *_ in whole], ROOM):
                width = max(len(ids) for ids, *_ in part)
                ids = torch.tensor([line + [0] * (width - len(line)) for line, *_ in part], device=self.device)
                mask = torch.tensor([[1] * len(line) + [0] * (width - len(line)) for line, *_ in part], device=self.device)
                state = self.body(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                rows = [row for row, (_, places, *_) in enumerate(part) for _ in places]
                scores = self.letters_at(state[rows, [place for _, places, *_ in part for place in places]])
                blocked = torch.tensor([[team >= teams for team in range(len(change.TEAMS))] for _, places, _, teams in part for _ in places], device=self.device)
                piece = torch.nn.functional.cross_entropy(scores.masked_fill(blocked, -1e4), torch.tensor([answer for _, _, answers, _ in part for answer in answers], device=self.device), reduction='sum') / total
                if not math.isfinite(piece.item()):
                    raise ValueError('Nonfinite loss')
                piece.backward()
                loss += piece.item()
            torch.nn.utils.clip_grad_norm_(self.weights, 1.0)
            optimizer.step(), plan.step(), optimizer.zero_grad()
            losses.append(loss)
            if step % 50 == 49 or step == steps - 1:
                print('step', step + 1, 'of', steps, 'loss', round(statistics.mean(losses[-50:]), 4), round(time.perf_counter() - started), 's', flush=True)
            if clock and time.perf_counter() - started > clock:
                raise TimeoutError('Practice took longer than allowed')
        return losses


change.practice_rounds, change.Reader = practice_rounds, Reader

if __name__ == '__main__':
    change.main()
