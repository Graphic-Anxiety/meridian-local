"""Meridian learns from your reviews.

Every approve or reject of an inferred type or link is saved in ``feedback.json`` in the workspace, with the
evidence that produced it (containment, name similarity, key overlap...). On the next inference:

1. **Your decisions stick.** A link or type you approved or rejected keeps that decision when sources are
   re-scanned. Rejected findings are not proposed again.
2. **Confidence is recalibrated.** A small logistic model per element kind is trained on your decisions. As
   reviews accumulate, it is blended into the confidence of new, similar findings. So if you keep rejecting
   links that rest on weak name matches, new weak-name links come in with lower confidence and wait for review
   instead of being auto-approved.

Everything stays on your machine. No model call is involved.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ontology.models import LinkType, ObjectType, Ontology, Status

BLEND_HALF = 10.0      # with this many reviews of a kind, learned and built-in scores weigh equally
MIN_TO_LEARN = 4       # and at least this many, with both verdicts present, before learning kicks in


def signature(el: Any) -> str | None:
    if isinstance(el, LinkType):
        cols = "+".join(el.via_columns) if el.is_composite else el.via.column   # single-column form unchanged
        return f"link:{el.via.system}.{el.via.table}.{cols}->{el.target_type}"
    if isinstance(el, ObjectType):
        return "type:" + "+".join(sorted(f"{b.system}.{b.table}" for b in el.bindings))
    return None


def features(el: Any) -> list[float] | None:
    """Evidence the inference used, as numbers in 0..1. The last entry is a bias term."""
    if isinstance(el, LinkType):
        return [el.containment, el.name_similarity, 1.0 if el.nullable else 0.0,
                1.0 if el.cardinality == "one_to_one" else 0.0, el.confidence, 1.0]
    if isinstance(el, ObjectType):
        ev = max(el.merge_evidence, key=lambda e: e.get("confidence", 0), default={})
        merged = 1.0 if len(el.bindings) > 1 else 0.0
        role_entity = 1.0 if all(b.table_role == "entity" for b in el.bindings) else 0.0
        return [merged, ev.get("name_similarity", 0.0), ev.get("key_overlap", 0.0), ev.get("label_overlap", 0.0),
                role_entity, el.confidence, 1.0]
    return None


def _fit(rows: list[tuple[list[float], int]], steps: int = 400, lr: float = 0.5, l2: float = 0.01) -> list[float]:
    w = [0.0] * len(rows[0][0])
    for _ in range(steps):
        grad = [0.0] * len(w)
        for x, y in rows:
            p = 1 / (1 + math.exp(-sum(wi * xi for wi, xi in zip(w, x))))
            for i, xi in enumerate(x):
                grad[i] += (p - y) * xi
        w = [wi - lr * (g / len(rows) + l2 * wi) for wi, g in zip(w, grad)]
    return w


class Learner:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.items: list[dict[str, Any]] = []
        if self.path.exists():
            try:
                self.items = json.loads(self.path.read_text(encoding="utf-8")).get("feedback", [])
            except (ValueError, AttributeError):
                self.items = []

    def save(self) -> None:
        self.path.write_text(json.dumps({"feedback": self.items}, indent=2), encoding="utf-8")

    def record(self, el: Any, status: str) -> bool:
        sig, x = signature(el), features(el)
        if sig is None or x is None or status not in ("approved", "rejected"):
            return False
        self.items = [i for i in self.items if i["signature"] != sig]       # latest decision wins
        self.items.append({"signature": sig, "kind": sig.split(":", 1)[0], "verdict": 1 if status == "approved" else 0,
                           "features": x, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        self.save()
        return True

    def decisions(self) -> dict[str, int]:
        return {i["signature"]: i["verdict"] for i in self.items}

    def model(self, kind: str) -> tuple[list[float], int] | None:
        rows = [(i["features"], i["verdict"]) for i in self.items if i["kind"] == kind]
        if len(rows) < MIN_TO_LEARN or len({y for _, y in rows}) < 2 or len({len(x) for x, _ in rows}) != 1:
            return None
        return _fit(rows), len(rows)

    def apply(self, onto: Ontology) -> dict[str, int]:
        """Re-apply past decisions and recalibrate confidence. Returns counts for the summary line."""
        decided, stats = self.decisions(), {"kept_approved": 0, "kept_rejected": 0, "recalibrated": 0}
        models = {k: self.model(k) for k in ("link", "type")}
        for el in list(onto.object_types) + list(onto.link_types):
            sig = signature(el)
            if sig in decided:
                if decided[sig]:
                    el.status = Status.approved
                    el.rationale += " | You approved this before."
                    stats["kept_approved"] += 1
                else:
                    el.status = Status.rejected
                    el.confidence = min(el.confidence, 0.3)
                    el.rationale += " | You rejected this before; it stays rejected."
                    stats["kept_rejected"] += 1
                continue
            m = models.get(sig.split(":", 1)[0]) if sig else None
            if not m:
                continue
            w, n = m
            x = features(el)
            p = 1 / (1 + math.exp(-sum(wi * xi for wi, xi in zip(w, x))))
            a = n / (n + BLEND_HALF)
            new = round(min(0.99, max(0.0, (1 - a) * el.confidence + a * p)), 2)
            if abs(new - el.confidence) >= 0.01:
                el.rationale += (f" | Adjusted {el.confidence:.2f} -> {new:.2f} from {n} of your past reviews of "
                                 f"similar {sig.split(':', 1)[0]}s.")
                el.confidence = new
                stats["recalibrated"] += 1
        return stats
