from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .base import ColumnSchema, Connector, ConnectorError


class JSONAPIConnector(Connector):
    """Mimics a REST API: each resource lives in ``<dir>/<resource>.json`` shaped
    like a list response ``{"data": [...], "meta": {...}}``. Writes behave like
    POST (append) and PATCH (merge fields) and are persisted atomically."""

    kind = "json_api"

    def __init__(self, name: str, path: str | Path, writable: bool = True, **options: Any) -> None:
        super().__init__(name, writable, **options)
        self.path = Path(path)

    def _file(self, table: str) -> Path:
        f = self.path / f"{table}.json"
        if not f.exists():
            raise ConnectorError(f"no such resource '{table}' in {self.path}")
        return f

    def _load(self, table: str) -> dict[str, Any]:
        payload = json.loads(self._file(table).read_text(encoding="utf-8"))
        if isinstance(payload, list):
            payload = {"data": payload}
        return payload

    def _save(self, table: str, payload: dict[str, Any]) -> None:
        target = self._file(table)
        fd, tmp = tempfile.mkstemp(dir=self.path, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp, target)

    def list_tables(self) -> list[str]:
        return sorted(p.stem for p in self.path.glob("*.json"))

    def read_rows(self, table: str, limit: int | None = None) -> list[dict[str, Any]]:
        data = self._load(table).get("data", [])
        return [dict(r) for r in (data[:limit] if limit else data)]

    def schema(self, table: str) -> list[ColumnSchema]:
        seen: dict[str, str] = {}
        for r in self.read_rows(table):
            for k, v in r.items():
                if k not in seen or seen[k] == "null":
                    seen[k] = type(v).__name__ if v is not None else "null"
        return [ColumnSchema(name=k, native_type=t) for k, t in seen.items()]

    def write_row(self, table: str, row: dict[str, Any]) -> dict[str, Any]:
        self._require_writable()
        payload = self._load(table)
        payload.setdefault("data", []).append(row)
        self._save(table, payload)
        return row

    def update_row(self, table: str, key_column: str, key: Any, changes: dict[str, Any]) -> dict[str, Any]:
        self._require_writable()
        payload = self._load(table)
        for r in payload.get("data", []):
            if str(r.get(key_column)) == str(key):
                r.update(changes)
                self._save(table, payload)
                return dict(r)
        raise ConnectorError(f"{table}: no row with {key_column}={key!r}")
