"""Source connectors and the registry that builds them from sources.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import ColumnSchema, Connector, ConnectorError
from .csv_conn import CSVDirConnector
from .jsonapi_conn import JSONAPIConnector
from .sqlite_conn import SQLiteConnector

CONNECTOR_KINDS: dict[str, type[Connector]] = {
    SQLiteConnector.kind: SQLiteConnector,
    CSVDirConnector.kind: CSVDirConnector,
    JSONAPIConnector.kind: JSONAPIConnector,
}


def register_connector(cls: type[Connector]) -> type[Connector]:
    """Decorator/function to plug in a new connector kind."""
    CONNECTOR_KINDS[cls.kind] = cls
    return cls


def build_connector(spec: dict[str, Any], base_dir: Path) -> Connector:
    kind = spec["kind"]
    if kind not in CONNECTOR_KINDS:
        raise ConnectorError(f"unknown connector kind '{kind}'. Known: {sorted(CONNECTOR_KINDS)}")
    opts = {k: v for k, v in spec.items() if k not in {"kind", "name", "path", "writable"}}
    path = Path(spec["path"])
    if not path.is_absolute():
        path = base_dir / path
    cls = CONNECTOR_KINDS[kind]
    writable = bool(spec.get("writable", False))
    return cls(spec["name"], path=path, writable=writable, **opts)


__all__ = [
    "Connector", "ColumnSchema", "ConnectorError", "SQLiteConnector", "CSVDirConnector",
    "JSONAPIConnector", "CONNECTOR_KINDS", "register_connector", "build_connector",
]
