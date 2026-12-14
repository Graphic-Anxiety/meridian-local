from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from .base import ColumnSchema, Connector, ConnectorError

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _ident(name: str) -> str:
    if not _IDENT.match(name):
        raise ConnectorError(f"invalid identifier: {name!r}")
    return f'"{name}"'


class SQLiteConnector(Connector):
    kind = "sqlite"

    def __init__(self, name: str, path: str | Path, writable: bool = False, **options: Any) -> None:
        super().__init__(name, writable, **options)
        self.path = Path(path)

    def _conn(self) -> sqlite3.Connection:
        if not self.path.exists():
            raise ConnectorError(f"SQLite file not found: {self.path}")
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def list_tables(self) -> list[str]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            ).fetchall()
        return [r["name"] for r in rows]

    def read_rows(self, table: str, limit: int | None = None) -> list[dict[str, Any]]:
        sql = f"SELECT * FROM {_ident(table)}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._conn() as c:
            return [dict(r) for r in c.execute(sql).fetchall()]

    def schema(self, table: str) -> list[ColumnSchema]:
        with self._conn() as c:
            rows = c.execute(f"PRAGMA table_info({_ident(table)})").fetchall()
        return [ColumnSchema(name=r["name"], native_type=r["type"] or "unknown") for r in rows]

    def find_row(self, table: str, key_column: str, key: Any) -> dict[str, Any] | None:
        with self._conn() as c:
            r = c.execute(f"SELECT * FROM {_ident(table)} WHERE {_ident(key_column)} = ?", (key,)).fetchone()
        return dict(r) if r else None

    def write_row(self, table: str, row: dict[str, Any]) -> dict[str, Any]:
        self._require_writable()
        cols = ", ".join(_ident(k) for k in row)
        qs = ", ".join("?" for _ in row)
        with self._conn() as c:
            c.execute(f"INSERT INTO {_ident(table)} ({cols}) VALUES ({qs})", list(row.values()))
        return dict(row)

    def update_row(self, table: str, key_column: str, key: Any, changes: dict[str, Any]) -> dict[str, Any]:
        self._require_writable()
        sets = ", ".join(f"{_ident(k)} = ?" for k in changes)
        with self._conn() as c:
            cur = c.execute(
                f"UPDATE {_ident(table)} SET {sets} WHERE {_ident(key_column)} = ?", [*changes.values(), key]
            )
            if cur.rowcount == 0:
                raise ConnectorError(f"{table}: no row with {key_column}={key!r}")
        row = self.find_row(table, key_column, key)
        assert row is not None
        return row
