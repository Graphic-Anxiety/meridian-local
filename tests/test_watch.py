import csv
import json

import pytest

from meridian import watch
from meridian.pipeline import Meridian


def _ready(tmp_path):
    m = Meridian(tmp_path / "ws")
    m.init()
    m.discover(); m.infer(); m.approve_above(0.0)
    return m


def test_first_watch_after_discover_compares_to_that_profile_and_reports_no_change(tmp_path):
    m = _ready(tmp_path)
    r = watch.run(m)
    assert not r["first_scan"] and not r["shape_changed"] and not r["reinferred"]
    assert "no changes" in watch.render(r)
    assert (m.ws.home / "watch_snapshot.json").exists() and (m.ws.home / "watch_log.jsonl").exists()


def test_new_column_and_table_trigger_reinference_and_keep_approvals(tmp_path):
    m = _ready(tmp_path)
    watch.run(m)
    approved = {r["element"] for r in m.ontology.summary_rows() if r["status"] == "approved"}
    src = next(p for p in (m.ws.home / "sources").rglob("*.csv"))
    rows = list(csv.reader(src.open(encoding="utf-8")))
    rows[0].append("shiny_new_flag")
    for r in rows[1:]:
        r.append("x")
    csv.writer(src.open("w", newline="", encoding="utf-8")).writerows(rows)
    rep = watch.run(m)
    assert rep["shape_changed"] and rep["reinferred"]
    assert any("shiny_new_flag" in c for c in rep["changes"]["new_columns"])
    kept = {r["element"] for r in m.ontology.summary_rows() if r["status"] == "approved"}
    assert approved & kept                                   # earlier decisions survive the re-scan
    assert "shiny_new_flag" in watch.render(rep)
    assert not watch.run(m)["shape_changed"]                 # steady again


def test_diff_ignores_small_row_noise_and_flags_big_swings():
    old = {"a.t": {"rows": 10, "cols": {"x": "integer"}}, "a.big": {"rows": 1000, "cols": {"x": "integer"}}}
    new = {"a.t": {"rows": 25, "cols": {"x": "string"}}, "a.big": {"rows": 1500, "cols": {"x": "integer"}}}
    d = watch.diff_snapshots(old, new)
    assert d["type_changes"] == ["a.t.x: integer -> string"]
    assert d["row_swings"] == ["a.big: 1000 -> 1500 rows"]


def test_fail_on_change_exit_code(tmp_path, capsys):
    from meridian.cli import main
    m = _ready(tmp_path)
    watch.run(m)
    src = next(p for p in (m.ws.home / "sources").rglob("*.csv"))
    src.unlink()
    with pytest.raises(SystemExit) as e:
        main(["--home", str(m.ws.home), "watch", "--fail-on-change"])
    assert e.value.code == 2
