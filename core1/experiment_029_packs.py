"""Ask a served model to invent settings (people, items, meetings, stocks, duties) for memory worlds."""
import asyncio
import json
import random
import re
import sys

from .changing_world import good_pack
from .experiment_029 import Client, OUT

FIELDS = ("farming", "hospital wards", "film sets", "schools", "ships and harbours", "restaurants", "sports clubs", "museums", "software teams", "charities",
          "construction sites", "laboratories", "hotels", "families", "music groups", "shops", "local councils", "repair workshops", "travel groups", "libraries",
          "newsrooms", "factories", "gardens and parks", "airfields", "festivals", "student houses", "emergency services", "craft studios", "religious communities", "warehouses")
PROMPT = """Invent one small group of people who work or live together, in the field of {f}. Reply with JSON only, with these keys:
"setting": a short description starting with "a" or "an", at most six words.
"people": 8 different first names from varied cultures, starting with different letters.
"items": 8 single physical things passed between people, one to three words each, lower case, no "the", no word shared between two items.
"meetings": 5 events held during a week, one to three words each, lower case, no word shared between two of them, no weekday or time of day in the name.
"stocks": 5 plural things that are counted, one or two words each, lower case.
"duties": 4 jobs one person at a time is responsible for, one to three words each, lower case, named as a thing to do, never starting with a verb in the he/she form: "kennel cleaning", "front desk", "stock ordering".
"other_team": the name of a different, similar group elsewhere, starting with "the".
No word may appear in two of the lists. Idea number {n}: be unusual."""


def good(p):
    try:
        if [len(p[k]) for k in ("people", "items", "meetings", "stocks", "duties")] != [8, 8, 5, 5, 4]:
            return False
        names = p["items"] + p["meetings"] + p["stocks"] + p["duties"]; words = [w for n in names for w in re.sub(r"^the ", "", n).split()]
        return (len(set(words)) == len(words) and len({n for n in p["people"]}) == 8 and all(re.fullmatch(r"[A-Z][a-zA-Z]+", n) for n in p["people"])
                and all(re.fullmatch(r"[a-z][a-z \-]+", n) for n in names) and all(n.endswith("s") for n in p["stocks"])
                and isinstance(p["setting"], str) and p["setting"].startswith(("a ", "an ")) and p["other_team"].startswith("the "))
    except (KeyError, TypeError):
        return False


async def main(out, count, seed):
    rng = random.Random(seed); got = {}
    async with Client(192, family="oss" if len(sys.argv) > 4 else "qwen") as c:
        async def one(i):
            t = await c.ask(PROMPT.format(f=rng.choice(FIELDS), n=rng.randrange(10000)), 1500, 1.0, seed=seed * 100000 + i)
            try:
                p = json.loads(t[t.index("{"):t.rindex("}") + 1])
            except ValueError:
                return
            if good(p) and good_pack(p):
                got.setdefault(tuple(sorted(p["items"]))[:3], p)
        await asyncio.gather(*[one(i) for i in range(count)])
    (OUT / out).write_text(json.dumps(list(got.values()))); print(len(got), "settings from", count); print(json.dumps(list(got.values())[:2]))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])))
