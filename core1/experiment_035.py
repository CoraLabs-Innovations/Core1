"""035: a public memory test made by others (the Wikipedia and code parts of MINTEval). What did it say 49 versions ago, when was it first said, how many values has it had?

`export` splits the public files by whole histories into an open half (every choice is made there) and a closed half; `run` lets one way of remembering answer; `score` compares.
Ways: `look`  a model writes short programs over a memory that keeps every version (version_store, lookup). `read`  a model reads the whole history, as first version and numbered changes."""
from __future__ import annotations

import argparse
import asyncio
import collections
import gzip
import hashlib
import json
import random
import re
import time
from pathlib import Path

from . import lookup as lu
from .version_store import Store

HERE = Path(__file__).resolve().parents[1]; OUT = HERE / "runs" / "035"; DATA = OUT / "data"
PARTS = ("wiki_revisions", "github_commits"); TYPES = ("history", "ordering", "multi-hop", "simple", "counting")
PERSON = re.compile(r"\b(editor|user(name)?|contributor|author|committer|who|whose|whom|developer)\b", re.I)  # the public files hold no names of editors, so such questions have no answer in them
SAMPLE = {"history": (120, 120), "ordering": (70, 70), "simple": (40, 40), "multi-hop": (40, 40), "counting": (33, 40)}
CLOSED = {"history": (211, 224), "ordering": (104, 111), "multi-hop": (82, 65), "simple": (59, 66), "counting": (26, 53)}  # how many questions the closed half has: the weights of the first check
READ = """You answer questions about the past of {what}. Below is its whole history: the oldest version in full, then every later version as its changes (lines starting with - were taken out, lines starting with + were put in). There are {n} versions, numbered 0 (oldest) to {last} (latest); each heading says when it was saved and how many versions before the latest it is. A version holds everything that earlier versions put in and nobody took out since.

{history}

----------
Think as long as you need. Then write as your last line: ANSWER: <answer>
{form}

Answered questions from other histories, to show the form:
{examples}

Question: {question}"""


def rank(part, row):
    return hashlib.sha256(f"{part}:{row}".encode()).hexdigest()


def export(a):
    import pyarrow.parquet as pq
    DATA.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        rows, open_ = pq.read_table(f"{a.files}/{part}.parquet").to_pylist(), set(json.loads(Path(f"{a.open}/{part}-dev.json").read_text())["dev"])
        assert all(i in open_ for i in range(len(rows)) if int(rank(part, i), 16) % 2 == 0)
        for name, keep in (("open", open_), ("closed", set(range(len(rows))) - open_)):
            d = [dict(row=i, part=part, contexts=rows[i]["contexts"], questions=[dict(q, id=f"{part[0]}{i}.{j}") for j, q in enumerate(rows[i]["questions"]) if not PERSON.search(q["question"])]) for i in sorted(keep)]
            raw = json.dumps(d).encode(); (DATA / f"{part}-{name}.json.gz").write_bytes(gzip.compress(raw, 6, mtime=0)); print(part, name, "histories", len(d), "questions", sum(len(h["questions"]) for h in d), hashlib.sha256(raw).hexdigest()[:16])


def fold(h):
    """The open half in three parts by whole histories: 0 and 1 to practise on, 2 to see whether practice helped."""
    return int(hashlib.sha256(f"practice:{h['part']}:{h['row']}".encode()).hexdigest(), 16) % 3


def pairs(a):
    """Practice from the model's own look-ups that ended in the right answer: for each question the `--tries` attempts with the fewest programs. Each turn is one example."""
    by, out = collections.defaultdict(list), []
    for f in a.files:
        for r in json.loads((OUT / f).read_text())["rows"]:
            if r["right"] and r.get("said") and not any("Error" in s for _, s in r["log"]):
                by[r["id"]].append(r)
    for rs in by.values():
        seen = set()
        for r in sorted(rs, key=lambda r: (len(r["log"]), r["j"])):
            key = tuple(c for c, _ in r["log"])
            if key in seen or not key or len(seen) == a.tries:
                continue
            seen.add(key); before = ""
            for m in r["said"]:
                if m["role"] == "user":
                    before += ("<|im_start|>user\n" if before else "") + m["content"]
                else:
                    out.append((before, m["content"].strip())); before += f"<|im_end|>\n<|im_start|>assistant\n{m['content'].strip()}<|im_end|>\n"
    random.Random(1).shuffle(out); (OUT / a.out).write_text(json.dumps(out)); print("questions", len(by), "examples", len(out))


def load(half="open"):
    return [h for part in PARTS for h in json.loads(gzip.decompress((DATA / f"{part}-{half}.json.gz").read_bytes()))]


def pick(hist, size=1.0):
    """The ten solved examples (one of each type and part, from histories that are then not asked about) and the sample of the first check, in hash order."""
    order = lambda h, q: hashlib.sha256(q["id"].encode()).hexdigest()  # noqa: E731
    all_ = sorted(((h, q) for h in hist for q in h["questions"]), key=lambda z: order(*z)); shots, used, out = [], set(), []
    for t in TYPES:
        for part in PARTS:
            h, q = next((h, q) for h, q in all_ if q["question_type"] == t and h["part"] == part and (part, h["row"]) not in used and len(q["answer"]) < 60); used.add((part, h["row"])); shots.append((h, q))
    for t in TYPES:
        for part, n in zip(PARTS, SAMPLE[t]):
            out += [(h, q) for h, q in all_ if q["question_type"] == t and h["part"] == part and (part, h["row"]) not in used][:round(n * size)]
    return "\n".join(f"Q: {q['question']}\nANSWER: {q['answer']}" for _, q in shots), out


def told(h, store):
    """The whole history as text."""
    n = len(h["contexts"]); look = lu.Look(store); head = lambda i: f"######## Version {i} | {look.date(i)} | {n - 1 - i} before the latest"  # noqa: E731
    return "\n\n".join([head(0) + "\n" + h["contexts"][0]["content"]] + [head(i) + "\n" + (h["contexts"][i]["content"] if store.project else look.changes(i) or "(no change)") for i in range(1, n)])


class Talk:
    """A served model. Counts tokens: read, read again from its own store, written, and replies that ran out of room."""

    def __init__(self, port, think, tokens, width):
        self.url, self.think, self.n, self.gate, self.used = f"http://127.0.0.1:{port}/v1/chat/completions", think, tokens, asyncio.Semaphore(width), collections.Counter()

    async def __aenter__(self):
        import aiohttp
        self.s = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), connector=aiohttp.TCPConnector(limit=0, force_close=True)); return self  # a fresh connection each time: a kept one may be closed by the server just as it is used

    async def __aexit__(self, *_):
        await self.s.close()

    async def say(self, messages, seed, heat=None):
        on = self.think != "off"; body = dict(model="m", messages=messages, max_tokens=self.n, seed=seed, chat_template_kwargs=dict(enable_thinking=on, **(dict(reasoning_effort=self.think) if on else {})), **(dict(temperature=1.0, top_p=.95, top_k=20) if on else dict(temperature=.7 if heat is None else heat, top_p=.95)))
        async with self.gate:
            for k in range(10):
                d = None
                try:
                    async with self.s.post(self.url, json=body) as r:
                        d = await r.json()
                    c, u = d["choices"][0], d["usage"]; self.used.update(calls=1, read=u["prompt_tokens"], again=(u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0, written=u["completion_tokens"], cut=c["finish_reason"] == "length"); return (c["message"].get("content") or "").split("</think>")[-1]
                except Exception as e:  # noqa: BLE001 - keep the run alive
                    err = repr(e) + str(d)[:300]
                    if d and "maximum context length" in str(d):
                        self.used.update(too_long=1); return None
                    await asyncio.sleep(2 * k + 1)
        raise RuntimeError(err)


async def look(talk, store, question, shots, rounds, seed, heat):
    """The model writes programs until it answers. At the end it has to answer."""
    msgs = [dict(role="user", content=lu.ask(store, question, shots, rounds))]; desk, log = None, []
    try:
        for r in range(rounds + 2):
            out = await talk.say(msgs, seed + 101 * r, heat) or ""; code, got = lu.program(out), lu.answer(out)
            if got and (not code or out.rfind("ANSWER") > out.rfind("```")) or r > rounds:
                return got, log, msgs + [dict(role="assistant", content=out)]
            msgs.append(dict(role="assistant", content=out or "(no reply)"))
            if code and r < rounds:
                if desk is None:
                    desk = await asyncio.to_thread(lu.Desk, store)
                seen = await asyncio.to_thread(desk.run, code); log.append([code, seen[:600]]); left = rounds - r - 1
                msgs.append(dict(role="user", content=f"It printed:\n{seen}\n\n" + (f"You may write {left} more program{'s' * (left > 1)}, or answer with a last line ANSWER: ..." if left else "Now answer: write one last line ANSWER: ...")))
            else:
                msgs.append(dict(role="user", content="Write one last line now: ANSWER: <your best answer>" if r >= rounds else "Write one program in a ```python block, or answer with a last line ANSWER: ..."))
    finally:
        if desk:
            desk.close()
    return None, log, None


async def run(a):
    hist = load(a.half); shots, todo = pick(hist, a.size); stores, texts = {}, {}
    if a.practise:
        a_, b_ = map(int, a.practise.split("/")); used = {q["id"] for h, q in todo if fold(h) == 2}; shown = {ln[3:] for ln in shots.split("\n") if ln.startswith("Q: ")}
        todo = [(h, q) for h in hist if fold(h) < 2 and not any(q["question"] in shown for q in h["questions"]) for q in h["questions"]]; assert not used & {q["id"] for _, q in todo}; todo = sorted(todo, key=lambda z: rank("p", z[1]["id"]))[a_::b_]
    todo = [z for z in todo if fold(z[0]) == 2] if a.unseen else todo
    todo = todo if a.half == "open" else [(h, q) for h in hist for q in h["questions"]]
    for h, _ in todo:
        k = (h["part"], h["row"])
        if k not in stores:
            stores[k] = Store(h["contexts"], h["part"] == "github_commits")
            if a.way == "read":
                texts[k] = told(h, stores[k])
    todo.sort(key=lambda z: (z[0]["part"], z[0]["row"])) if a.way == "read" else random.Random(1).shuffle(todo)
    rows, t0, path = [], time.time(), OUT / a.out; path.parent.mkdir(parents=True, exist_ok=True); room = asyncio.Semaphore(a.width)

    async def one(h, q, j):
        async with room:
            k = (h["part"], h["row"]); s = stores[k]; log = said = None
            if a.way == "read":
                out = await talk.say([dict(role="user", content=READ.format(form=lu.FORM, what="a software project" if s.project else "a Wikipedia article", n=len(s.versions), last=len(s.versions) - 1, history=texts[k], examples=shots, question=q["question"]))], 7 + j, a.heat); got = lu.answer(out or "") if out is not None else "too long"
            else:
                got, log, said = await look(talk, s, q["question"], shots, a.rounds, 7 + 1000 * j, a.heat)
            rows.append(dict(id=q["id"], part=h["part"], row=h["row"], type=q["question_type"], j=j, got=got, right=got is not None and lu.plain(got) == lu.plain(q["answer"]), log=log)); rows[-1].update(dict(said=said) if a.practise and rows[-1]["right"] else {})
            if len(rows) % 50 == 0:
                save(False); print(len(rows), "of", len(todo) * a.tries, "right", sum(r["right"] for r in rows), round(time.time() - t0), "s", dict(talk.used), flush=True)

    def save(done):
        path.write_text(json.dumps(dict(way=a.way, half=a.half, model=a.name, think=a.think, tokens=a.tokens, rounds=a.rounds, tries=a.tries, heat=a.heat, seconds=round(time.time() - t0), used=dict(talk.used), done=done, rows=rows)))

    async with Talk(a.port, a.think, a.tokens, a.calls) as talk:
        had = {(r["id"], r["j"]) for f in a.files for r in json.loads((OUT / f).read_text())["rows"]}
        bad = [x for x in await asyncio.gather(*(one(h, q, j) for h, q in todo for j in range(a.tries) if (q["id"], j) not in had), return_exceptions=True) if x is not None]; save(not bad); print("failed", len(bad), bad[:2])
    print("DONE", len(rows), "right", sum(r["right"] for r in rows), round(time.time() - t0), "s", dict(talk.used))


def table(d):
    """Right answers by part and type, and together with the weights of the closed half."""
    c = collections.defaultdict(list)
    for r in d["rows"]:
        c[r["type"], r["part"]].append(r["right"])
    cell = {k: sum(v) / len(v) for k, v in c.items()}; w = {(t, p): CLOSED[t][i] for t in TYPES for i, p in enumerate(PARTS) if (t, p) in cell}
    return cell, sum(w[k] * cell[k] for k in w) / sum(w.values()), {p: sum(w[k] * cell[k] for k in w if k[1] == p) / max(1, sum(w[k] for k in w if k[1] == p)) for p in PARTS}


def score(a):
    for f in a.files:
        d = json.loads((OUT / f).read_text()); cell, all_, by = table(d); n = len({r["id"] for r in d["rows"]})
        print(f"{f}: {d['way']} {d['model']} think {d['think']} | questions {n} x {d['tries']}{'' if d['done'] else ' (unfinished)'} | weighted {100 * all_:.1f} | wiki {100 * by[PARTS[0]]:.1f} code {100 * by[PARTS[1]]:.1f} | " + ", ".join(f"{t} {'/'.join(f'{100 * cell[t, p]:.0f}' if (t, p) in cell else '-' for p in PARTS)}" for t in TYPES) + f" | {d['seconds']} s, {d['used']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("do", choices=["export", "run", "score", "pairs"]); p.add_argument("files", nargs="*"); p.add_argument("--open"); p.add_argument("--half", default="open"); p.add_argument("--way", default="look"); p.add_argument("--out"); p.add_argument("--name", default="m")
    for n, v in {"port": 8000, "tokens": 8000, "rounds": 6, "tries": 1, "width": 64, "calls": 64}.items():
        p.add_argument(f"--{n}", type=int, default=v)
    p.add_argument("--unseen", action="store_true"); p.add_argument("--practise", help="i/n: the i-th of n parts of the practice questions; keeps what was said"); p.add_argument("--think", default="high"); p.add_argument("--heat", type=float); p.add_argument("--size", type=float, default=1.0); a = p.parse_args()
    if a.do == "export":
        a.files = a.files[0]; export(a)
    elif a.do == "pairs":
        pairs(a)
    elif a.do == "run":
        asyncio.run(run(a))
    else:
        score(a)
