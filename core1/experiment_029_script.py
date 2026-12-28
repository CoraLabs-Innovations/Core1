"""A rival with no language model: word lists and patterns that turn a message into operations.

Written by a reviewer against the first version of the messages (97.5% of edits right there), then extended to match shortened names.
"""
from __future__ import annotations

import collections
import json
import re
import sys

from . import changing_world as cw
from .changing_world import DAYS, State, edited, same

NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))


def strip(s):
    return re.sub(r"^the ", "", s)


def nums(t):
    out=[]
    for m in re.finditer(r"\b(?:(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](one|two|three|four|five|six|seven|eight|nine))?|(\d+)|("+"|".join(NUM)+r")|(a dozen))\b(?!\s*(?:am|pm|o'clock|:))",t):
        v=int(m[3]) if m[3] else TENS[m[1]]+(NUM[m[2]] if m[2] else 0) if m[1] else 12 if m[5] else NUM[m[4]]
        out.append((m.start(),v))
    return out
DAY=r"(mon|tue|wed|thu|fri)[a-z]*day"
def clock_of(t):
    d=re.search(DAY,t); 
    h=re.search(r"\b(\d{1,2})(?::00)?\s*(am|pm|a\.m|p\.m)|\b("+"|".join(list(NUM)[1:13])+r")\s*(am|pm|a\.m|p\.m|in the (?:morning|afternoon)|o'clock)|\b(noon|midday)\b|\b(\d{1,2}):00",t)
    if not d or not h: return None
    if h[5]: hr=12
    elif h[6]: hr=int(h[6])
    else:
        hr=int(h[1]) if h[1] else NUM[h[3]]; ap=(h[2] or h[4]); pm=ap.startswith("p") or "afternoon" in ap or (ap=="o'clock" and hr<8); hr=hr%12+(12 if pm else 0)
    return n2t([x.lower() for x in DAYS].index(d[1])*24+hr)
NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))


def strip(s):
    return re.sub(r"^the ", "", s)
def find(t, names):
    """Things named in a message, in order: full names first, then single words that belong to only one thing."""
    got, u = [], t; words = collections.Counter(w for n in names for w in set(strip(n).split()) if len(w) > 2)
    for n in sorted(names, key=lambda n: -len(strip(n))):
        core = re.sub(r"s$", "s?", re.escape(strip(n)).replace(r"\ ", r"[\s-]+").replace(r"\-", r"[\s-]?")); m = re.search(r"\b" + core + r"(?:s|es)?\b", u)
        if m:
            got.append((m.start(), n)); u = u[:m.start()] + "#" * (m.end() - m.start()) + u[m.end():]
    for n in names:
        if n not in [x for _, x in got]:
            for w in strip(n).split():
                m = words[w] == 1 and re.search(r"\b" + re.escape(re.sub(r"(?:es|s|ing)$", "", w)) + r"\w{0,3}\b", u)
                if m:
                    got.append((m.start(), n)); break
    return [n for _, n in sorted(got)]


def parse(msg,kinds,people):
    t=msg.lower().replace("’","'").replace("untill","until").replace("another dozen","another 12"); has=lambda p:re.search(p,t) is not None
    S=find(t,kinds); P=[p for _,p in sorted((m.start(),p) for p in people for m in [re.search(r"\b"+p.lower()+r"(?:'?s)?\b",t)] if m)]
    K=[kinds[s] for s in S]
    if has(r"their own\b|over there|nothing to do with (?:us|our)|unrelated|separate from (?:us|our|what|any)|not (?:us|ours)\b|no (?:connection|bearing|relation|link)|doesn't (?:concern|affect|involve|touch) (?:us|our)|does not (?:concern|affect|involve)|(?:street clinic|players|ridge team|sister shop|elmtown)"): return ("none",)
    if has(r"last (?:year|season)|back then|a year ago"): return ("none",)
    BACK=r"\b(?:back|bacc?k+|bakc|return(?:ed|s)?|re-?joined|(?:here|around|in[^.]{0,20}|with us) again|in the building)\b"
    if not S:
        if len(P)==2 and has(r"\b(?:all|every\w*|each|entire|whole|full)\b"):
            a,b=P; duty=has(r"dut(?:y|ies)|responsib|jobs?\b|roles?\b|tasks?\b") and not has(r"(?:not|no|rather than|excluding)[^.,;]{0,25}(?:dut|job|role|task|responsib)|(?:dut\w+|jobs|roles|responsib\w+)[^.]{0,20}(?:unchanged|stay|remain|aren't|not (?:included|part|affected))|items?\b|physical|equipment|gear|belongings|things")
            if has(r"\b(?:by|with|to|of|had|used to|from|once|belong\w*|sitting)\s+"+b.lower()+r"|"+b.lower()+r"(?:'?s\b|\s+(?:had|used|was|once|previously|formerly))") and not has(r"\b"+a.lower()+r"\b[^.]{0,60}\b(?:hand(?:ed|ing)|gave|giv\w+|pass\w*|transferred|turned)\b[^.]{0,60}\b(?:to\s+)?"+b.lower()) and not has(r"\b"+a.lower()+r"'s (?:dut|item|resp|job|things)|(?:by|of|to|with|from)\s+"+a.lower()): return ("all",{x for x,y in kinds.items() if y==("duty" if duty or not has(r"item|physical|equipment|gear|belongings|things|holding|held") else "item")},b,a)
            give=has(a.lower()+r"\b[^.]{0,60}\b(?:hand\w*|gave|giv\w+|pass\w*|transfer\w*|turn\w*|over to|left|sign\w*|surrender\w*|relinquish\w*)\b[^.]{0,80}\b"+b.lower()) and not has(r"(?:previously|formerly|once)[^.]{0,25}"+b.lower())
            if has(r"\b"+b.lower()+r"'?s\b[^.]{0,30}(?:dut|item|resp|job|task|role|things|gear)") : give=False
            if has(r"\b(?:to|with|by|on)\s+"+b.lower()) : give=True
            if has(r"\b(?:to|by)\s+"+a.lower()): give=False
            src,dst=(a,b) if give else (b,a); kd="duty" if duty else "item"
            return ("all",{x for x,y in kinds.items() if y==kd},src,dst)
        if len(P)==1 and has(BACK) and not has(r"\bfilm|movie|traffic|\bcold\b|weather|\brain|weekend|\blunch|birthday"): return ("back",P[0])
        return ("none",)
    if has(r"mistake|error\b|erron|in error|revert|roll(?:ed|ing)? (?:it |them )?back|by accident|accident|blunder|oops|undo|restored to|was wrong|rescinded|mix-?up|messed up|going back to (?:how|what|the)|bad call") and not has(r"\b(?:until|untill|till|til|once|while|when)\b[^.]{0,40}\b(?:back|return|away|out|gets)") and not has(r"\babsence"): return ("undo",S[0])
    if len(S)==1 and kinds[S[0]] in("item","duty") and len(P)>=2 and has(r"\b(?:until|untill|till|til|once|while|when|upon|absence|for now)\b") and has(r"back|return|away|absence|out\b|gets in"):
        m=re.search(r"(?:until|untill|till|til|once|while|upon|when|for|through|of)\s+(?:the (?:duration|return) of\s+)?("+"|".join(p.lower() for p in P)+r")\b",t); c=next((p for p in P if m and p.lower()==m[1]),P[1]); w=next(p for p in P if p!=c)
        return ("loan",S[0],w,c)
    pair=[s for s in S if kinds[s]=="item"]
    if len(pair)>=2:
        a,b=pair[:2]
        if has(r"separat|no longer|\bapart\b|split|aren't|anymore|isn't|uncoupled|different places|unpaired|two different"): return ("apart",a,b)
        if has(r"swap|switch|\btrad|exchang|changed hands|the other had") and not has(r"together|pair|as a set|from now on|from here"): return ("swap",a,b)
        return ("join",b,a)
    if has(r"\?|\b(?:might|may be|maybe|perhaps|consider\w*|considered|possib\w+|thinking|thought|idea|talk of|toying|wonder\w*|suggest\w*|propos\w+|undecided|tentativ\w*|leaning|floating|could|debating|mulling|weighing|discuss\w*|option|if we)\b|(?:nothing|not|no|hasn't|haven't|isn't|n't|yet to be|nobody's)[^.]{0,30}(?:decided|settled|confirmed|final|decision|set in stone|commit|certain|definite|locked|agreed|made any|official)|does anyone|anyone know") : return ("none",)
    if has(r"\bstill\b|remain|continu|unchanged|same as (?:before|always|ever|it)|no change|hasn't changed|as (?:always|usual)\b|nothing has changed") and len(S)==1: return ("none",)
    mt=[s for s in S if kinds[s]=="meeting"]; st=[s for s in S if kinds[s]=="stock"]; du=[s for s in S if kinds[s]=="duty"]
    if len(du)>=2: return ("swap",du[0],du[1])
    if len(mt)>=2:
        a,b=mt[:2]
        if has(r"swap|(?:times|slots)[^.]*switched|switched (?:times?|slots|places|with|around)|\btrad|exchang|vice versa"): return ("swap",a,b)
        N=[v for _,v in nums(t)]; n=(re.search(r"\b(an|one|two|a couple of|1|2)[\s-]+(?:full )?(?:hours?|hrs?)",t)); off=0
        if n: off={"an":1,"one":1,"1":1}.get(n[1],2); off*=-1 if has(r"hours?[^.]{0,25}(?:before|prior|ahead|earlier)") else 1
        return ("copy",a,b,off)
    if len(mt)==1:
        s=mt[0]; n=re.search(r"\b(a|an|one|two|three|\d|a couple of|a full)[\s-]+(?:full |whole )?(day|hour|hr)s?",t)
        if n and has(r"earlier|later|back|forward|ahead|behind|after|\bup\b|advanced|delay|slip|sooner|push"):
            v={"a":1,"an":1,"one":1,"two":2,"three":3,"a couple of":2,"a full":1}.get(n[1]) or int(n[1]); v*=24 if n[2]=="day" else 1
            early=has(r"earlier|forward|ahead|\bup by\b|moved up|bumped up|advanced|sooner") and not has(r"later|behind|pushed back|slipped")
            return ("shift",s,-v if early else v)
        c=clock_of(t)
        return ("set",s,c) if c else ("none",)
    if len(st)>=2:
        a,b=st[:2]; N=nums(re.sub(r"one[- ](?:for|to)[- ]one","",t))
        if len(N)>=2:
            u=t; pa=find(t,[a]) and re.search(r"\b"+re.escape(strip(a))[:-1],t).start(); 
            return ("trade",a,N[0][1],b,N[1][1])
        return ("match",a,b)
    if len(st)==1:
        s=st[0]; at=re.search(re.escape(s[:-1]),t); N=nums(t)
        if not N: return ("none",)
        v=min(N,key=lambda z:abs(z[0]-(at.start() if at else 0)))[1]
        if has(r"total|recount|count|tally|tallies|inventory|exactly|stands at|sitting at|comes? (?:out )?to|came (?:out )?to|altogether") and not has(r"\bmore\b|additional|another|extra|used|gone|taken"): return ("set",s,str(v))
        if has(r"used|gone|taken|\bout\b|no longer|removed|missing|down\b|consumed|fewer|less|finished|left the|depleted|withdrawn|pulled|lost|broken|discard|accounted for"): return ("add",s,-v)
        if has(r"more|another|additional|extra|arriv|came in|come in|deliver|received|added|new|picked up|\bin\b"): return ("add",s,v)
        return ("set",s,str(v))
    if len(S)==1 and P:
        return ("set",S[0],P[0] if not (len(P)>1 and has(r"\bto\s+"+P[1].lower())) else P[1])
    return ("none",)


def operations(intent, kinds):
    """The script's reading, written in the common operation language."""
    k, *x = intent
    if k == "set":
        return f"set {x[0]} = {x[1]}"
    if k == "loan":
        return f"set {x[0]} = {x[1]} until {x[2]} is back"
    if k == "back":
        return f"back {x[0]}"
    if k == "swap":
        return f"set {x[0]} = {x[1]}\nset {x[1]} = {x[0]}"
    if k == "all":
        return f"all {'duties' if x[0] and all(kinds[s] == 'duty' for s in x[0]) else 'items'} {x[1]} -> {x[2]}"
    if k == "undo":
        return f"undo {x[0]}"
    if k in ("join", "apart"):
        return f"{'join' if k == 'join' else 'split'} {x[0]} + {x[1]}"
    if k == "shift":
        return f"set {x[0]} = {x[0]} {'+' if x[1] > 0 else '-'} {abs(x[1])}h"
    if k == "copy":
        return f"set {x[0]} = {x[1]}" + (f" {'+' if x[2] > 0 else '-'} {abs(x[2])}h" if x[2] else "")
    if k == "add":
        return f"set {x[0]} = {x[0]} {'+' if x[1] > 0 else '-'} {abs(x[1])}"
    if k == "trade":
        return f"set {x[0]} = {x[0]} - {x[1]}\nset {x[2]} = {x[2]} + {x[3]}"
    return f"set {x[0]} = {x[1]}" if k == "match" else "none"


def read(message, h):
    try:
        return operations(parse(message, h["slots"], h["people"]), h["slots"])
    except Exception:  # noqa: BLE001 - a pattern that trips over a message counts as not understood
        return "none"


def main(path):
    hs = json.load(open(path)); rows = collections.defaultdict(list); curve = collections.defaultdict(list)
    for h in hs:
        w = State.read(h["start"], h["slots"])
        for i, e in enumerate(h["events"]):
            ops = read(e["message"], h); w.run(ops)
            if i + 1 in (10, 30, 100, 300, 1000, 2000, 3000):
                curve[i + 1].append(sum(w.answers()[s] == v for s, v in e["answers"].items()) / len(e["answers"]))
            if e["manner"] == "plain":
                continue
            x = State.read(e["before"], h["slots"]); true, _ = edited(x, e["edit"]); x.run(ops); ok = same(x, true); quiet = e["edit"] == "no change"
            rows["quiet" if quiet else "new kinds" if e["kind"] in cw.UNSEEN else "known kinds"].append(ok); rows["quiet: " * quiet + e["manner"]].append(ok)
            if not quiet:
                rows["all changes"].append(ok)
    print({k: round(100 * sum(v) / len(v), 1) for k, v in sorted(rows.items())}); print("history", {k: round(100 * sum(v) / len(v), 1) for k, v in curve.items()})


if __name__ == "__main__":
    main(sys.argv[1])
