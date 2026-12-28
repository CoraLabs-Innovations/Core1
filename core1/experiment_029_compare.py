"""Experiment 029: compare methods on the same histories.

python -m core1.experiment_029_compare core1=notes-core1.json qwen4=notes-qwen4.json ... [--at 300]
The first method is compared with each other one. Histories are resampled as a whole, because errors inside one history hang together.
"""
import argparse
import json
import random
from pathlib import Path


def interval(gaps, rounds=10000, seed=0):
    rng = random.Random(seed); n = len(gaps)
    means = sorted(sum(rng.choice(gaps) for _ in range(n)) / n for _ in range(rounds))
    return means[int(.025 * rounds)], means[int(.975 * rounds)]


def table(files, at):
    data = {name: {r["history"]: {int(k): v for k, v in r["accuracy"].items()} for r in json.loads(Path(f).read_text())} for name, f in files}
    first = files[0][0]; out = {}
    for name in data:
        got = {h: 100 * r[at] for h, r in data[name].items() if at in r}
        row = dict(histories=len(got), accuracy=round(sum(got.values()) / max(1, len(got)), 1))
        both = [h for h in got if at in data[first].get(h, {})]
        if name != first and both:
            gaps = [100 * data[first][h][at] - got[h] for h in both]; low, high = interval(gaps)
            row.update(paired=len(both), lead=round(sum(gaps) / len(gaps), 1), low=round(low, 1), high=round(high, 1))
        out[name] = row
    return out


def mistakes(files, rounds=10000, seed=0):
    """New mistakes per 100 messages, whole memories without any mistake, and questions asked; with the first method's share of each other method's mistakes."""
    data = {name: {r["history"]: r for r in json.loads(Path(f).read_text())} for name, f in files}; first = data[files[0][0]]; rng = random.Random(seed)
    rate = lambda rs, a="misread", b="judged": 100 * sum(r[a] for r in rs) / max(1, sum(r[b] for r in rs))  # noqa: E731
    for name, rows in data.items():
        rs = list(rows.values()); row = dict(histories=len(rs), messages=sum(r["steps"] for r in rs), mistakes=sum(r["misread"] for r in rs), per_100=round(rate(rs), 3), lines_gone_wrong_per_100=round(rate(rs, "slips", "steps"), 3),
                                             perfect=sum(r["first_wrong"] is None for r in rs), asked_per_100=round(rate([dict(r, unsure=r.get("unsure", 0)) for r in rs], "unsure", "steps"), 2))
        both = sorted(set(rows) & set(first))
        if rows is not first and both:
            ratios, clean = [], []
            for _ in range(rounds):
                pick = [rng.choice(both) for _ in both]; theirs = rate([rows[h] for h in pick]); ratios.append(rate([first[h] for h in pick]) / theirs if theirs else float("inf"))
                clean.append(sum((first[h]["first_wrong"] is None) - (rows[h]["first_wrong"] is None) for h in pick) / len(pick))
            ratios.sort(); clean.sort(); k, m = int(.025 * rounds), int(.975 * rounds); theirs = rate([rows[h] for h in both])
            row.update(paired=len(both), share_of_its_mistakes=round(rate([first[h] for h in both]) / theirs, 3) if theirs else None, low=round(ratios[k], 3), high=round(ratios[m], 3),
                       more_perfect_memories=round(100 * sum((first[h]["first_wrong"] is None) - (rows[h]["first_wrong"] is None) for h in both) / len(both), 1), perfect_low=round(100 * clean[k], 1), perfect_high=round(100 * clean[m], 1))
        print("  ", name, json.dumps(row))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--at", type=int, nargs="*", default=[100, 300])
    a = p.parse_args(); files = [tuple(x.split("=", 1)) for x in a.files]
    for at in a.at:
        print(f"after {at} messages")
        for name, row in table(files, at).items():
            print("  ", name, json.dumps(row))
    print("mistakes")
    mistakes(files)
