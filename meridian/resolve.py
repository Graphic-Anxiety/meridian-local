"""`meridian dedupe`: probabilistic entity resolution with a review queue.

The graph build already merges records that share a key or a normalized name. This looks at what is left: objects of
the same type whose names are *almost* the same ("Acme Industrial" vs "Acme Industries", "Jon Smith" vs "John Smith")
and scores each pair from the name plus supporting evidence (email domain, phone digits, address/postal text, shared
city). Pairs above AUTO_AT are reported as likely duplicates; pairs between REVIEW_AT and AUTO_AT go to a review queue.
Nothing is merged or written back automatically: a person says `same` or `different`, the decision is remembered in
resolve.json (hash of the pair, so it survives rebuilds) and a `different` pair never comes back.
Decisions also shift the thresholds a little: if people keep saying `different` for borderline pairs, the queue
gets stricter; if they keep saying `same`, it gets looser. Pure Python, no model calls, no network.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from typing import Any

from .utils import normalize_org_name, is_blank

AUTO_AT = 0.93        # at or above: likely the same entity
REVIEW_AT = 0.80      # at or above: a human should look
MAX_BLOCK = 400       # skip absurdly large blocks (a shared first token like "the") instead of going quadratic
EVIDENCE_KEYS = ("email", "phone", "address", "postal", "zip", "city")
_STRONG_PHONE_DIGITS = 7


def _digits(v: Any) -> str:
    return re.sub(r"\D", "", str(v))


def _words(name: str) -> list[str]:
    return [w for w in normalize_org_name(name).split() if w]


def _stem(w: str) -> str:
    for suf in ("ies", "ing", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def name_score(a: str, b: str) -> float:
    """0..1 similarity of two names: best of token-set overlap and character ratio, on normalized forms."""
    wa, wb = [_stem(w) for w in _words(a)], [_stem(w) for w in _words(b)]
    if not wa or not wb:
        return 0.0
    ja, jb = " ".join(wa), " ".join(wb)
    if ja == jb:
        return 1.0
    seq = SequenceMatcher(None, ja, jb).ratio()
    sa, sb = set(wa), set(wb)
    jac = len(sa & sb) / len(sa | sb)
    # an abbreviation of the first word with the rest equal ("J Smith" / "John Smith") counts as a near match
    if len(wa) == len(wb) and wa[1:] == wb[1:] and wa[0][0] == wb[0][0] and min(len(wa[0]), len(wb[0])) == 1:
        seq = max(seq, 0.9)
    return round(max(seq, 0.5 * seq + 0.5 * jac), 4)


def _evidence(pa: dict[str, Any], pb: dict[str, Any]) -> tuple[float, list[str]]:
    """Bonus (positive) or penalty (negative) from properties that corroborate or contradict a name match."""
    bonus, why = 0.0, []
    def pick(p: dict[str, Any]) -> dict[str, list[Any]]:
        out: dict[str, list[Any]] = defaultdict(list)
        for k, v in p.items():
            if is_blank(v) or isinstance(v, (list, dict)):
                continue
            lk = k.lower()
            for e in EVIDENCE_KEYS:
                if e in lk:
                    out[e].append(v)
        return out
    ea, eb = pick(pa), pick(pb)
    for kind in EVIDENCE_KEYS:
        if kind not in ea or kind not in eb:
            continue
        va, vb = ea[kind][0], eb[kind][0]
        if kind == "email":
            da, db = str(va).lower().split("@")[-1], str(vb).lower().split("@")[-1]
            if str(va).lower() == str(vb).lower():
                bonus += 0.12; why.append("same email")
            elif da == db:
                bonus += 0.04; why.append("same email domain")
            elif da and db:
                bonus -= 0.05; why.append("different email domains")
        elif kind == "phone":
            x, y = _digits(va)[-_STRONG_PHONE_DIGITS:], _digits(vb)[-_STRONG_PHONE_DIGITS:]
            if len(x) == len(y) == _STRONG_PHONE_DIGITS:
                if x == y:
                    bonus += 0.12; why.append("same phone")
                else:
                    bonus -= 0.06; why.append("different phone")
        elif kind in ("postal", "zip"):
            if _digits(va) and _digits(va) == _digits(vb):
                bonus += 0.05; why.append("same postal code")
            elif _digits(va) and _digits(vb):
                bonus -= 0.05; why.append("different postal code")
        else:  # address, city: fuzzy text
            r = SequenceMatcher(None, str(va).lower(), str(vb).lower()).ratio()
            if r >= 0.85:
                bonus += 0.06; why.append(f"similar {kind}")
            elif r < 0.5:
                bonus -= 0.04; why.append(f"different {kind}")
    return max(-0.15, min(0.2, bonus)), why


def pair_id(a: str, b: str) -> str:
    x, y = sorted((a, b))
    return f"{x}~{y}"


class Decisions:
    """Human answers on borderline pairs, persisted next to the workspace."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.data: dict[str, Any] = {"pairs": {}}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
                self.data.setdefault("pairs", {})
            except (OSError, ValueError):
                pass

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")

    def get(self, pid: str) -> str | None:
        return self.data["pairs"].get(pid, {}).get("decision")

    def set(self, pid: str, decision: str, score: float) -> None:
        if decision not in ("same", "different"):
            raise ValueError("decision must be 'same' or 'different'")
        self.data["pairs"][pid] = {"decision": decision, "score": round(score, 3)}
        self.save()

    def thresholds(self) -> tuple[float, float]:
        """Review band adapts: many 'different' answers on borderline pairs raise REVIEW_AT, many 'same' lower it."""
        same = [p["score"] for p in self.data["pairs"].values() if p["decision"] == "same"]
        diff = [p["score"] for p in self.data["pairs"].values() if p["decision"] == "different"]
        review = REVIEW_AT
        if len(diff) >= 3:
            review = min(AUTO_AT - 0.03, max(review, sum(sorted(diff)[-3:]) / 3 + 0.01))
        if len(same) >= 3:
            review = max(0.7, min(review, sum(sorted(same)[:3]) / 3 - 0.01))
        return AUTO_AT, round(review, 3)


def candidates(objects: list[dict[str, Any]], decisions: Decisions | None = None) -> list[dict[str, Any]]:
    """Scored pairs for objects of ONE type, best first, minus pairs a person already answered."""
    auto_at, review_at = (decisions.thresholds() if decisions else (AUTO_AT, REVIEW_AT))
    blocks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for o in objects:
        ws = _words(o.get("title") or "")
        if not ws:
            continue
        for w in {ws[0][:4], ws[-1][:4]}:       # block on the start of the first and last word: cheap, tolerant of typos
            blocks[w].append(o)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for group in blocks.values():
        if len(group) > MAX_BLOCK:
            continue
        for a, b in combinations(group, 2):
            pid = pair_id(a["id"], b["id"])
            if pid in seen or a["id"] == b["id"]:
                continue
            seen.add(pid)
            if decisions and decisions.get(pid):
                continue
            base = name_score(a.get("title") or "", b.get("title") or "")
            if base < review_at - 0.2:
                continue
            bonus, why = _evidence(a.get("properties") or {}, b.get("properties") or {})
            score = round(min(1.0, max(0.0, base + bonus)), 3)
            if score < review_at:
                continue
            out.append({"pair": pid, "type": a["type"], "a": {"id": a["id"], "title": a["title"]},
                        "b": {"id": b["id"], "title": b["title"]}, "name_score": base, "score": score,
                        "band": "likely" if score >= auto_at else "review", "evidence": why})
    out.sort(key=lambda r: (-r["score"], r["pair"]))
    return out


def name_like(objects: list[dict[str, Any]]) -> bool:
    """True when titles look like names of things (short, no long digit runs). Invoices, tickets and other records
    titled by a number or a sentence are transactions, not entities: two of them looking alike is not a duplicate."""
    if not objects:
        return False
    ok = sum(1 for o in objects
             if 0 < len((o.get("title") or "").split()) <= 5 and not re.search(r"\d{3,}", o.get("title") or ""))
    return ok / len(objects) >= 0.7


def find(store, decisions: Decisions, type_name: str | None = None) -> list[dict[str, Any]]:
    types = [type_name] if type_name else sorted({o["type"] for o in store.objects()})
    res: list[dict[str, Any]] = []
    for t in types:
        objs = store.objects(t)
        if name_like(objs):
            res += candidates(objs, decisions)
    res.sort(key=lambda r: (-r["score"], r["pair"]))
    return res


def render(rows: list[dict[str, Any]], limit: int = 30) -> str:
    if not rows:
        return "dedupe: no near-duplicate records waiting for review."
    lines = [f"dedupe: {len(rows)} possible duplicate pair(s) (score 0-1; answer with `meridian dedupe --same ID` or `--different ID`):"]
    for r in rows[:limit]:
        ev = f"  [{', '.join(r['evidence'])}]" if r["evidence"] else ""
        lines.append(f"  {r['score']:.2f} {r['band']:<6} {r['type']}: {r['a']['title']!r} ~ {r['b']['title']!r}{ev}\n"
                     f"         id: {r['pair']}")
    if len(rows) > limit:
        lines.append(f"  ... and {len(rows) - limit} more (--limit to see them)")
    return "\n".join(lines)
