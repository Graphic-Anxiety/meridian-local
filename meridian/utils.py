"""Small, dependency-free helpers shared across Meridian: value parsing,
key normalization, name handling and text similarity."""
from __future__ import annotations

import re
from datetime import date, datetime
from difflib import SequenceMatcher
from typing import Any, Iterable

_MONEY_RE = re.compile(r"^\s*-?\$?\s*-?[\d,]+(\.\d+)?\s*$")
_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y", "%Y/%m/%d")
_DATETIME_FORMATS = ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f")

ORG_SUFFIXES = {"inc", "llc", "l", "c", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "group"}
ID_TOKENS = {"id", "ref", "no", "num", "number", "key", "code", "fk", "uuid", "nbr"}


def is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def parse_number(value: Any) -> float | None:
    """Parse ints, floats and money-ish strings like '$12,345.00'."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and _MONEY_RE.match(value):
        cleaned = value.replace("$", "").replace(",", "").replace(" ", "")
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def parse_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    s = value.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    dt = parse_datetime(s)
    return dt.date() if dt else None


def parse_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None
    s = value.strip()
    for fmt in _DATETIME_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def normalize_key(value: Any) -> str | None:
    """Canonical form of an identifier so 'ACC-0012', 'acct-012' and 12 all become '12'.

    Strategy: if the value contains a run of digits, take the last run and strip
    zero padding. Otherwise lower-case and strip non-alphanumerics."""
    if is_blank(value):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    s = str(value).strip()
    digits = re.findall(r"\d+", s)
    if digits:
        return digits[-1].lstrip("0") or "0"
    return re.sub(r"[^a-z0-9]", "", s.lower()) or None


KEY_SEP = "|"


def composite_key(parts: Iterable[Any]) -> str:
    """Join the values of a multi-column key into one stable string, e.g. ('SO-1', 2) -> 'SO-1|2'.

    '\\' and '|' inside a part are escaped first, so two different tuples can never produce the same string
    (('a|b', 'c') -> 'a\\|b|c' but ('a', 'b|c') -> 'a|b\\|c'). Blank parts become ''. Ints and int-valued
    floats are written the same way (1 and 1.0 -> '1') because CSV and SQLite disagree on them.
    """
    out = []
    for v in parts:
        if is_blank(v):
            s = ""
        elif isinstance(v, float) and v.is_integer():
            s = str(int(v))
        else:
            s = str(v).strip() if isinstance(v, str) else str(v)
        out.append(s.replace("\\", "\\\\").replace(KEY_SEP, "\\" + KEY_SEP))
    return KEY_SEP.join(out)


def split_composite_key(key: str) -> list[str]:
    """Inverse of ``composite_key`` (parts come back as strings)."""
    parts, cur, i = [], [], 0
    while i < len(key):
        ch = key[i]
        if ch == "\\" and i + 1 < len(key):
            cur.append(key[i + 1])
            i += 2
            continue
        if ch == KEY_SEP:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    parts.append("".join(cur))
    return parts


def normalize_composite_key(parts: Iterable[Any]) -> str:
    """Composite counterpart of ``normalize_key``: each part normalized, then joined."""
    return composite_key([normalize_key(v) or "" for v in parts])


def key_format(values: Iterable[Any]) -> dict[str, Any]:
    """Learn how keys are written in a column (prefix + zero-padding width) so
    Meridian can write values back in the source's own format."""
    vals = [str(v) for v in values if not is_blank(v)]
    if not vals:
        return {"kind": "raw"}
    if all(re.fullmatch(r"\d+", v) for v in vals) and not any(v.startswith("0") and len(v) > 1 for v in vals):
        return {"kind": "int"}
    prefixes, widths = set(), set()
    for v in vals:
        m = re.fullmatch(r"(.*?)(\d+)", v)
        if not m:
            return {"kind": "raw"}
        prefixes.add(m.group(1))
        widths.add(len(m.group(2)))
    if len(prefixes) == 1:
        prefix = prefixes.pop()
        width = widths.pop() if len(widths) == 1 else 0
        return {"kind": "pattern", "prefix": prefix, "width": width}
    return {"kind": "raw"}


def format_key(norm_key: str, fmt: dict[str, Any] | None) -> Any:
    if not fmt or fmt.get("kind") == "raw":
        return norm_key
    if fmt["kind"] == "int":
        return int(norm_key) if norm_key.isdigit() else norm_key
    width = int(fmt.get("width") or 0)
    return f"{fmt.get('prefix', '')}{norm_key.zfill(width) if width else norm_key}"


def value_pattern(value: Any) -> str:
    s = str(value)
    out = []
    for ch in s[:24]:
        if ch.isdigit():
            out.append("9")
        elif ch.isalpha():
            out.append("A")
        else:
            out.append(ch)
    return "".join(out)


def normalize_org_name(name: Any) -> str:
    if is_blank(name):
        return ""
    s = re.sub(r"[^a-z0-9 ]", " ", str(name).lower())
    toks = [t for t in s.split() if t not in ORG_SUFFIXES]
    return " ".join(toks)


def tokens(name: str) -> list[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", name)
    return [t for t in re.split(r"[^a-zA-Z0-9]+", s.lower()) if t]


def singular(word: str) -> str:
    w = word.lower()
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ses", "xes", "ches", "shes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def plural(word: str) -> str:
    w = word.lower()
    if w.endswith("y") and w[-2:-1] not in "aeiou":
        return w[:-1] + "ies"
    if w.endswith(("s", "x", "ch", "sh")):
        return w + "es"
    return w + "s"


def title_case(name: str) -> str:
    return " ".join(t.capitalize() for t in tokens(name)) or name


def pascal(name: str) -> str:
    return "".join(t.capitalize() for t in tokens(name))


def similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    a, b = a.lower(), b.lower()
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def fmt_money(v: float | None) -> str:
    return "n/a" if v is None else f"${v:,.0f}"


# ------------------------------------------------------------------ soft deletes
_DEL_FLAG = {"deleted", "is_deleted", "isdeleted", "del_flag", "removed", "is_removed", "archived", "is_archived",
             "voided", "is_void", "is_voided", "purged"}
_DEL_TS = {"deleted_at", "deleted_on", "deleted_date", "deletedat", "removed_at", "archived_at", "voided_at",
           "date_deleted", "deletion_date"}
_DEL_STATUS = {"deleted", "void", "voided", "removed", "purged", "archived"}
_TRUTHY = {"1", "true", "t", "y", "yes", "x"}


def detect_soft_delete(columns: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Find how a table marks rows as deleted without removing them. Empty dict if it doesn't.

    Deliberately narrow: "inactive", "closed" or "cancelled" are real business states, not deletions.
    """
    low = {c.lower(): c for c in columns}
    for name, col in low.items():
        if name in _DEL_TS:
            return {"column": col, "kind": "timestamp", "values": []}
    for name, col in low.items():
        if name in _DEL_FLAG:
            vals = {str(r.get(col)).strip().lower() for r in rows if not is_blank(r.get(col))}
            if vals and vals <= _TRUTHY | {"0", "false", "f", "n", "no", ""}:
                return {"column": col, "kind": "flag", "values": sorted(vals & _TRUTHY)}
    for name, col in low.items():
        if "status" in name or name in ("state", "record_state"):
            vals = {str(r.get(col)).strip().lower() for r in rows if not is_blank(r.get(col))}
            hit = vals & _DEL_STATUS
            if hit and len(vals) > len(hit):
                return {"column": col, "kind": "status", "values": sorted(hit)}
    return {}


def is_soft_deleted(row: dict[str, Any], rule: dict[str, Any]) -> bool:
    if not rule:
        return False
    v = row.get(rule["column"])
    if rule["kind"] == "timestamp":
        return not is_blank(v)
    return not is_blank(v) and str(v).strip().lower() in set(rule["values"])
