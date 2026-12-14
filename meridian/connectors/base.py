"""Connector interface. A connector exposes a source system as a set of tables
of rows (dicts). Writable connectors also support governed write-back."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel


class ColumnSchema(BaseModel):
    name: str
    native_type: str = "unknown"


class ConnectorError(RuntimeError):
    pass


class Connector(ABC):
    """Base class every source connector implements.

    Subclasses must set ``kind`` and implement the read methods. Writable
    connectors set ``writable = True`` and implement ``write_row``/``update_row``."""

    kind: str = "base"

    def __init__(self, name: str, writable: bool = False, **options: Any) -> None:
        self.name = name
        self.writable = writable
        self.options = options

    # ---- read -------------------------------------------------------------
    @abstractmethod
    def list_tables(self) -> list[str]: ...

    @abstractmethod
    def read_rows(self, table: str, limit: int | None = None) -> list[dict[str, Any]]: ...

    @abstractmethod
    def schema(self, table: str) -> list[ColumnSchema]: ...

    def find_row(self, table: str, key_column: str, key: Any) -> dict[str, Any] | None:
        for row in self.read_rows(table):
            if str(row.get(key_column)) == str(key):
                return row
        return None

    # ---- write ------------------------------------------------------------
    def write_row(self, table: str, row: dict[str, Any]) -> dict[str, Any]:
        raise ConnectorError(f"source '{self.name}' is read-only")

    def update_row(self, table: str, key_column: str, key: Any, changes: dict[str, Any]) -> dict[str, Any]:
        raise ConnectorError(f"source '{self.name}' is read-only")

    def _require_writable(self) -> None:
        if not self.writable:
            raise ConnectorError(f"source '{self.name}' is read-only")

    def describe(self) -> dict[str, Any]:
        tables = self.list_tables()
        return {
            "name": self.name,
            "kind": self.kind,
            "writable": self.writable,
            "tables": [{"name": t, "rows": len(self.read_rows(t))} for t in tables],
        }
