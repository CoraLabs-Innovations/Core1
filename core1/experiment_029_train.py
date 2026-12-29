"""Practise one edit at a time on invented histories, then fold the adapter into a copy of the model for serving."""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import statistics
import time
from pathlib import Path

from .changing_world import RULES
from .experiment_029 import board, short_prompt

HUB = Path("artifacts/hub/models--Qwen--Qwen3.5-4B/snapshots")


def examples(paths, seed, how, clean=False):
    """(instruction, answer) for every message, from the right record and, where there is one, from a damaged record (not when `clean`)."""
    rng, out = random.Random(seed), []
    for p in paths:
        for h in json.loads(Path(p).read_text()):
            for e in h["events"]:
                if e.get("ok") is False or (e["manner"] == "plain" and rng.random() < .5):
                    continue
                for x in [e] + ([e["hurt"]] if "hurt" in e and not clean else []):
                    out.append((short_prompt(h["setting"], board(h, x["before"]).text(True), e["message"], how, RULES if rng.random() < .2 else ""), x["edit"] if how == "edit" else x["ops"]))
    rng.shuffle(out)
    return out


def learn(a):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed); torch.backends.cuda.matmul.allow_tf32 = True
    base = next(HUB.iterdir()); tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True).to("cuda")
    model = (PeftModel.from_pretrained(model, a.start, is_trainable=True) if a.start else
             get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules="all-linear", task_type="CAUSAL_LM")))
    weights = [w for w in model.parameters() if w.requires_grad]
    head, tail = tok.apply_chat_template([dict(role="user", content="\u241f")], add_generation_prompt=True, enable_thinking=False, tokenize=False).split("\u241f")
    data = ([tuple(x) for x in json.loads(Path(a.pairs).read_text())] if a.pairs else examples(a.data, a.seed, a.how, a.clean))[a.skip:][:a.limit or None]; enc = lambda t: tok.encode(t, add_special_tokens=False)  # noqa: E731
    data = [(enc(head + p + tail), enc(e) + [tok.convert_tokens_to_ids("<|im_end|>")]) for p, e in data]
    batches = []
    for i in range(0, len(data), 512):  # texts of like length together, at most `room` places in a batch
        part = []
        for x in sorted(data[i:i + 512], key=lambda x: len(x[0]) + len(x[1])):
            if part and (len(part) + 1) * (len(x[0]) + len(x[1])) > a.room:
                batches.append(part); part = []
            part.append(x)
        batches.append(part)
    random.Random(a.seed).shuffle(batches)
    steps = len(batches); warm = max(1, steps // 20); model.train()
    opt = torch.optim.AdamW(weights, lr=a.rate, weight_decay=.01, fused=True)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (.05 + .475 * (1 + math.cos(math.pi * min(1, s / steps)))))
    t, losses, seen = time.time(), [], 0
    for s, part in enumerate(batches):
        w = max(len(p) + len(e) for p, e in part)
        ids = torch.tensor([p + e + [0] * (w - len(p) - len(e)) for p, e in part], device="cuda")
        mask = torch.tensor([[1] * (len(p) + len(e)) + [0] * (w - len(p) - len(e)) for p, e in part], device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            state = model.get_base_model().model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        rows = [(i, len(p) - 1 + k) for i, (p, e) in enumerate(part) for k in range(len(e))]
        at = state[[r for r, _ in rows], [c for _, c in rows]]
        with torch.autocast("cuda", torch.bfloat16):
            logits = model.get_base_model().lm_head(at)
        loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([x for _, e in part for x in e], device="cuda"))
        if not math.isfinite(loss.item()):
            raise ValueError("loss is not finite")
        loss.backward(); torch.nn.utils.clip_grad_norm_(weights, 1.0); opt.step(); plan.step(); opt.zero_grad(); losses.append(loss.item()); seen += int(mask.sum())
        if s % 50 == 49 or s == steps - 1:
            print("step", s + 1, "of", steps, "loss", round(statistics.mean(losses[-50:]), 5), round(time.time() - t), "s", round(seen / (time.time() - t)), "tokens/s", flush=True)
        if s % 400 == 399:
            model.save_pretrained(a.out + "-part")
    model.save_pretrained(a.out); print("SAVED", a.out, flush=True)


def fold(a):
    """Add the adapter to the stored weights, file by file, so that the serving software sees an ordinary model."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    base, out = next(HUB.iterdir()), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((Path(a.start) / "adapter_config.json").read_text()); scale = cfg["lora_alpha"] / cfg["r"]; low = {}
    with safe_open(Path(a.start) / "adapter_model.safetensors", "pt") as f:
        for k in f.keys():
            stem, side = k.removeprefix("base_model.model.").rsplit(".lora_", 1); low.setdefault(stem, {})[side[0]] = f.get_tensor(k).float().cuda()
    used = set()
    for p in base.iterdir():
        if p.suffix != ".safetensors":
            if p.is_file():
                shutil.copy(p.resolve(), out / p.name)
            continue
        with safe_open(p, "pt") as f:
            new = {}
            for k in f.keys():
                x = f.get_tensor(k); stem = k.removesuffix(".weight").replace("model.language_model.", "model.")
                if stem in low and k.endswith(".weight"):
                    x = (x.float().cuda() + scale * low[stem]["B"] @ low[stem]["A"]).to(x.dtype).cpu(); used.add(stem)
                new[k] = x.contiguous()
            save_file(new, out / p.name, metadata={"format": "pt"})
    assert used == set(low), sorted(set(low) - used)[:5]
    print("FOLDED", len(used), "layers into", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("learn", "fold")); p.add_argument("--data", nargs="*"); p.add_argument("--out", required=True)
    p.add_argument("--start"); p.add_argument("--pairs", help="ready (instruction, answer) pairs in place of --data"); p.add_argument("--how", default="edit"); p.add_argument("--rank", type=int, default=32); p.add_argument("--rate", type=float, default=2e-4); p.add_argument("--room", type=int, default=9000); p.add_argument("--clean", action="store_true", help="leave out the damaged records, to see what they are worth")
    p.add_argument("--limit", type=int, default=0); p.add_argument("--skip", type=int, default=0); p.add_argument("--seed", type=int, default=1)
    a = p.parse_args(); globals()[a.what](a)
