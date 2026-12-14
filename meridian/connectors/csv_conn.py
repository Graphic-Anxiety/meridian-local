from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .base import ColumnSchema, Connector, ConnectorError


class CSVDirConnector(Connector):
    """A directory of CSV files; each file is a table. Values are read as strings
    (empty string -> None), exactly like a nightly ERP export."""

    kind = "csv_dir"

    def __init__(self, name: str, path: str | Path, writable: bool = False, **options: Any) -> None:
        super().__init__(name, writable, **options)
        self.path = Path(path)

    def _file(self, table: str) -> Path:
        f = self.path / f"{table}.csv"
        if not f.exists():
            raise ConnectorError(f"no such table '{table}' in {self.path}")
        return f

    def list_tables(self) -> list[str]:
        return sorted(p.stem for p in self.path.glob("*.csv"))

    def read_rows(self, table: str, limit: int | None = None) -> list[dict[str, Any]]:
        with self._file(table).open(newline="", encoding="utf-8") as fh:
            rows = []
            for i, r in enumerate(csv.DictReader(fh)):
                if limit and i >= limit:
                    break
                rows.append({k: (v if v != "" else None) for k, v in r.items()})
        return rows

    def schema(self, table: str) -> list[ColumnSchema]:
        with self._file(table).open(newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh), [])
        return [ColumnSchema(name=h, native_type="text") for h in header]

    def _write_all(self, table: str, rows: list[dict[str, Any]], header: list[str]) -> None:
        with self._file(table).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=header)
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in header})

    def write_row(self, table: str, row: dict[str, Any]) -> dict[str, Any]:
        self._require_writable()
        header = [c.name for c in self.schema(table)]
        rows = self.read_rows(table) + [row]
        self._write_all(table, rows, header)
        return row

    def update_row(self, table: str, key_column: str, key: Any, changes: dict[str, Any]) -> dict[str, Any]:
        self._require_writable()
        header = [c.name for c in self.schema(table)]
        rows = self.read_rows(table)
        hit = None
        for r in rows:
            if str(r.get(key_column)) == str(key):
                r.update(changes)
                hit = r
        if hit is None:
            raise ConnectorError(f"{table}: no row with {key_column}={key!r}")
        self._write_all(table, rows, header)
        return hit
