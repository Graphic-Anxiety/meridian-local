from meridian import resolve
from meridian.cli import main


def o(i, title, **props):
    return {"id": i, "type": "Customer", "title": title, "properties": props}


def test_name_score_typos_and_suffixes():
    assert resolve.name_score("Acme Industrial Inc.", "ACME INDUSTRIAL INC") == 1.0
    assert resolve.name_score("Jon Smith", "John Smith") > 0.85
    assert resolve.name_score("J Smith", "John Smith") >= 0.9
    assert resolve.name_score("Acme Industries", "Zenith Foods") < 0.5


def test_candidates_bands_and_evidence():
    objs = [o("a", "Acme Industries", email="x@acme.com", postal="90210"),
            o("b", "Acme Industrial", email="y@acme.com", postal="90210"),
            o("c", "Acme Industrial", email="z@other.org", postal="10001"),
            o("d", "Zenith Foods")]
    rows = resolve.candidates(objs)
    pairs = {r["pair"]: r for r in rows}
    assert "a~b" in pairs and "same postal code" in pairs["a~b"]["evidence"]
    assert "a~c" not in pairs or pairs["a~b"]["score"] > pairs["a~c"]["score"]          # corroboration beats contradiction
    assert not any("d" in r["pair"].split("~") for r in rows)


def test_decisions_persist_and_hide(tmp_path):
    objs = [o("a", "Jon Smith"), o("b", "John Smith")]
    dec = resolve.Decisions(tmp_path / "r.json")
    row = resolve.candidates(objs, dec)[0]
    dec.set(row["pair"], "different", row["score"])
    assert resolve.candidates(objs, resolve.Decisions(tmp_path / "r.json")) == []
    try:
        dec.set("a~b", "maybe", 0.9)
        assert False
    except ValueError:
        pass


def test_thresholds_adapt(tmp_path):
    dec = resolve.Decisions(tmp_path / "r.json")
    base = dec.thresholds()[1]
    for i, s in enumerate((0.84, 0.85, 0.86)):
        dec.set(f"x{i}~y{i}", "different", s)
    assert dec.thresholds()[1] > base
    dec2 = resolve.Decisions(tmp_path / "r2.json")
    for i, s in enumerate((0.80, 0.80, 0.80)):
        dec2.set(f"x{i}~y{i}", "same", s)
    assert dec2.thresholds()[1] < base


def test_huge_block_skipped():
    objs = [o(f"i{i}", f"Common Name {i}") for i in range(resolve.MAX_BLOCK + 5)]
    assert resolve.candidates(objs) == []


def test_cli_dedupe_demo(tmp_path, capsys):
    main(["--home", str(tmp_path), "demo"])
    capsys.readouterr()
    main(["--home", str(tmp_path), "dedupe", "--json"])
    import json
    rows = json.loads(capsys.readouterr().out)
    assert isinstance(rows, list)
    if rows:
        main(["--home", str(tmp_path), "dedupe", "--different", rows[0]["pair"]])
        capsys.readouterr()
        main(["--home", str(tmp_path), "dedupe", "--json"])
        assert rows[0]["pair"] not in {r["pair"] for r in json.loads(capsys.readouterr().out)}


def test_transactional_types_skipped():
    assert not resolve.name_like([o(f"t{i}", f"Furnace short-cycling in HVAC zone {i} at site 2") for i in range(5)])
    assert not resolve.name_like([o(f"i{i}", f"INV-10{i}1") for i in range(5)])
    assert resolve.name_like([o("a", "Acme Industrial"), o("b", "Zenith Foods")])
