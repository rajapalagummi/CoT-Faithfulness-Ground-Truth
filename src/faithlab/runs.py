import hashlib
import json
import logging
import platform
import time
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path
from typing import Any

from pydantic import BaseModel

log = logging.getLogger("faithlab")


def key_of(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def manifest_path(stage_dir: Path) -> Path:
    return stage_dir / "manifest.json"


def is_done(stage_dir: Path, key: str) -> bool:
    path = manifest_path(stage_dir)
    return path.exists() and json.loads(path.read_text())["key"] == key


def stage_key(stage_dir: Path) -> str:
    return json.loads(manifest_path(stage_dir).read_text())["key"]


def finish(stage_dir: Path, key: str, started: float, info: dict[str, Any]) -> None:
    record = {
        "key": key,
        "seconds": round(time.time() - started, 1),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ["torch", "transformers", "peft"]},
        **info,
    }
    manifest_path(stage_dir).write_text(json.dumps(record, indent=2))
    log.info("stage %s done in %ss %s", stage_dir.name, record["seconds"], info)


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w") as f:
        for row in rows:
            f.write(row.model_dump_json() + "\n")
            count += 1
    return count


def append_jsonl(path: Path, rows: Iterable[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for row in rows:
            f.write(row.model_dump_json() + "\n")


def read_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    if not path.exists():
        return []
    return [model.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]
