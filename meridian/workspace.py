"""A Workspace is a directory holding everything for one deployment:

    sources.yaml      which source systems to connect to
    sources/          (demo only) the generated mock systems
    profile.json      output of discovery
    ontology.yaml     inferred + reviewed ontology
    meridian.db       unified object graph, action queue and audit log
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from .connectors import Connector, build_connector


def default_home() -> Path:
    return Path(os.environ.get("MERIDIAN_HOME", "workspace")).resolve()


class Workspace:
    def __init__(self, home: str | Path | None = None) -> None:
        self.home = Path(home).resolve() if home else default_home()

    # ---- paths --------------------------------------------------------------
    @property
    def sources_file(self) -> Path:
        return self.home / "sources.yaml"

    @property
    def profile_file(self) -> Path:
        return self.home / "profile.json"

    @property
    def ontology_file(self) -> Path:
        return self.home / "ontology.yaml"

    @property
    def db_file(self) -> Path:
        return self.home / "meridian.db"

    def exists(self) -> bool:
        return self.sources_file.exists()

    # ---- config ---------------------------------------------------------------
    def config(self) -> dict[str, Any]:
        if not self.sources_file.exists():
            raise FileNotFoundError(f"{self.sources_file} not found - run `python -m meridian init` first")
        return yaml.safe_load(self.sources_file.read_text(encoding="utf-8")) or {}

    @property
    def as_of(self) -> date:
        """Reference date for 'overdue' etc. Pinned in sources.yaml so demo data stays meaningful."""
        try:
            v = self.config().get("as_of")
        except FileNotFoundError:
            v = None
        return date.fromisoformat(str(v)) if v else date.today()

    @property
    def company(self) -> str:
        return str(self.config().get("company", "Unknown company"))

    def connectors(self) -> dict[str, Connector]:
        return {s["name"]: build_connector(s, self.home) for s in self.config().get("sources", [])}

    def source_specs(self) -> list[dict[str, Any]]:
        return list(self.config().get("sources", []))

    # ---- artifacts ----------------------------------------------------------
    def save_json(self, path: Path, data: Any) -> None:
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


__all__ = ["Workspace", "default_home"]
