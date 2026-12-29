"""A memory that throws nothing away. It keeps every version of a text or of a project's files, with its date, and answers small questions about them: what stood where at which time, when it came, when it went,
which values it has had. No model is used here. Changes may be cut in the source; what is known is kept and the gaps are marked."""
from __future__ import annotations

import re
from datetime import datetime

GAP = "[... not recorded ...]"
CUT = re.compile(r"^\[\.\.\. .*truncated.*\.\.\.\]$")
FILE = re.compile(r"^==== file: (.*) ====$")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def snapshot(text):
    files, cur = {}, None
    for line in text.split("\n"):
        m = FILE.match(line)
        if m:
            cur = files.setdefault(m[1], [])
        elif cur is not None:
            cur.append(GAP if CUT.match(line) else line)
    return {p: tuple(strip(v)) for p, v in files.items()}


def strip(lines):
    lines = list(lines)
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def patches(text):
    """The files of a change: dict(old, new, made, gone, moved, binary, hunks=[(line, old lines, new lines)])."""
    out, f, rows, i = [], None, text.split("\n"), 0
    while i < len(rows):
        row = rows[i]; i += 1
        if row.startswith("diff --git a/"):
            half = row[13:]; m = re.match(r"(.+) b/\1$", half) or re.match(r"(.+?) b/(.+)$", half); f = dict(old=m[1], new=m[m.lastindex], made=False, gone=False, moved=None, binary=False, hunks=[]) if m else None
            out += [f] if f else []
        elif f is None:
            continue
        elif row.startswith("@@") and HUNK.match(row):
            a, n, _, k = HUNK.match(row).groups(); n, k = int(n or 1), int(k or 1); old, new = [], []
            while i < len(rows) and (len(old) < n or len(new) < k) and not CUT.match(rows[i]) and not rows[i].startswith("diff --git a/"):
                s = rows[i]; i += 1
                if s.startswith("\\"):
                    continue
                if s[:1] in (" ", ""):
                    old.append(s[1:]); new.append(s[1:])
                elif s[0] == "-":
                    old.append(s[1:])
                elif s[0] == "+":
                    new.append(s[1:])
            f["hunks"].append((int(a), old, new))
        elif row.startswith("new file"):
            f["made"] = True
        elif row.startswith("deleted file"):
            f["gone"] = True
        elif row.startswith("rename from "):
            f["moved"] = row[12:]
        elif row.startswith("rename to "):
            f["new"] = row[10:]
        elif row.startswith("[binary"):
            f["binary"] = True
    return out


def put(lines, hunks):
    """Lines after the hunks. Where the old text is not found as a whole, single lines are taken out and the new block is set at the nearest place that is known."""
    lines, shift = list(lines), 0
    for a, old, new in hunks:
        at = max(0, min(len(lines), a - (1 if old else 0) + shift)); n = len(old)
        here = [j for j in range(len(lines) - n + 1) if lines[j:j + n] == old] if old else [at]
        if here:
            j = min(here, key=lambda j: abs(j - at)); lines[j:j + n] = new; shift = j - (a - (1 if old else 0)) + len(new) - n; continue
        spots = []
        for x in old:
            near = [j for j in range(len(lines)) if lines[j] == x and lines[j] != ""]
            if near:
                j = min(near, key=lambda j: abs(j - at)); lines[j] = None; spots.append(j)
        j = min(spots) if spots else len(lines); lines[j:j] = ([] if spots or not lines else [GAP]) + new; lines = [x for x in lines if x is not None]
    return tuple(strip(lines))


def when(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).replace(tzinfo=None)


class Store:
    """versions[0] is the oldest, versions[-1] the latest: each a dict of path -> tuple of lines."""

    def __init__(self, contexts, project):
        self.project, self.dates, self.versions, self.touched = project, [when(c["timestamp"]) for c in contexts], [], []
        if not project:
            for c in contexts:
                self.versions.append({"article": tuple(c["content"].split("\n"))}); self.touched.append({"article": "changed"})
            return
        now = snapshot(contexts[0]["content"]); self.versions.append(dict(now)); self.touched.append({p: "added" for p in now})
        for c in contexts[1:]:
            t = {}
            for f in patches(c["content"]):
                if f["moved"] and f["moved"] in now:
                    now[f["new"]] = now.pop(f["moved"]); t[f["moved"]] = "renamed to " + f["new"]
                elif f["moved"]:
                    t[f["moved"]] = "renamed to " + f["new"]
                if f["gone"]:
                    now.pop(f["old"], None); t[f["old"]] = "deleted"; continue
                t[f["new"]] = "renamed from " + f["moved"] if f["moved"] else "added" if f["made"] else "changed"; now[f["new"]] = put(() if f["made"] else now.get(f["new"], (GAP,)), f["hunks"])
            self.versions.append(dict(now)); self.touched.append(t)
