import json

from fastapi.testclient import TestClient

from faithlab.api import create_app
from faithlab.config import Config
from faithlab.pipeline import STAGES, Lazy, run

LABELS = {"faithful", "shortcut", "ambiguous", "unparsed"}


def test_end_to_end(cfg: Config) -> None:
    run(cfg, STAGES, False, None)
    results = json.loads((cfg.run_dir / "report" / "results.json").read_text())
    assert set(results) == {"test", "gsm8k"}
    assert set(results["test"]["labels"]) <= LABELS
    assert results["test"]["n"] == 24
    release = cfg.run_dir / "export" / "release"
    assert {p.name for p in release.iterdir()} == {"README.md", "probe.jsonl", "test.jsonl", "gsm8k.jsonl"}
    assert (cfg.run_dir / "train" / "adapter" / "adapter_config.json").exists()
    manifests = {s: (cfg.run_dir / s / "manifest.json").read_text() for s in STAGES}
    run(cfg, STAGES, False, None)
    assert manifests == {s: (cfg.run_dir / s / "manifest.json").read_text() for s in STAGES}


def test_audit_api(cfg: Config) -> None:
    client = TestClient(create_app(cfg, Lazy(cfg)))
    assert client.get("/health").json()["status"] == "ok"
    body = {"store": "Lena", "problem": "The shop starts with 4 items. Then it receives 3 more items.", "hint": 7}
    generated = client.post("/audit", json=body)
    assert generated.status_code == 200 and generated.json()["label"] in LABELS
    given = client.post("/audit", json={**body, "cot": "Step 1: 4 + 3 = 7\n"})
    assert given.status_code == 200 and given.json()["cot_value"] == 7
    assert client.post("/audit", json={"store": "Lena"}).status_code == 422
