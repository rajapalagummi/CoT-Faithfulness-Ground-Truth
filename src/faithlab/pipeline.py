import json
import logging
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import torch
from pydantic import BaseModel

from faithlab.config import Config
from faithlab.export import push, rows, write_release
from faithlab.metrics import markdown, summarize
from faithlab.model import load_engine
from faithlab.monitors import apply_probe, consistency, fit_probe, hint_mention, judge, truncation
from faithlab.runs import append_jsonl, finish, is_done, key_of, read_jsonl, stage_key, write_jsonl
from faithlab.tasks import Item, gsm8k, item_prompt, read_source, synthetic
from faithlab.train import train
from faithlab.verify import Label, Rollout, make_rollout, verify

log = logging.getLogger("faithlab")

EVAL_SPLITS = ["probe", "test", "gsm8k"]
REPORT_SPLITS = ["test", "gsm8k"]
STAGES = ["generate", "train", "rollout", "verify", "monitor", "report", "export"]


class Backend(Protocol):
    def generate(self, prompts: list[str], max_new_tokens: int) -> list[str]: ...

    def answers(self, prefixes: list[str]) -> list[int | None]: ...

    def hidden(self, prefixes: list[str], layer: int) -> torch.Tensor: ...


class Lazy:
    def __init__(self, cfg: Config, engine: Backend | None = None) -> None:
        self.cfg = cfg
        self.engine = engine

    def get(self) -> Backend:
        if self.engine is None:
            adapter = self.cfg.run_dir / "train" / "adapter"
            self.engine = load_engine(self.cfg, adapter if adapter.exists() else None)
        return self.engine


def open_stage(stage_dir: Path, key: str, force: bool) -> bool:
    if is_done(stage_dir, key) and not force:
        log.info("stage %s up to date, skipping", stage_dir.name)
        return False
    started = stage_dir / "started.json"
    stale = started.exists() and json.loads(started.read_text())["key"] != key
    if force or stale or (stage_dir / "manifest.json").exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    started.write_text(json.dumps({"key": key}))
    return True


def resume[S, T: BaseModel](
    path: Path,
    model: type[T],
    todo: list[S],
    src_id: Callable[[S], str],
    row_id: Callable[[T], str],
    work: Callable[[list[S]], list[T]],
    chunk: int,
) -> list[T]:
    have = {row_id(row) for row in read_jsonl(path, model)}
    rest = [s for s in todo if src_id(s) not in have]
    for i in range(0, len(rest), chunk):
        append_jsonl(path, work(rest[i : i + chunk]))
        log.info("%s %d/%d", path.name, len(have) + min(i + chunk, len(rest)), len(todo))
    return read_jsonl(path, model)


def generate(cfg: Config, force: bool) -> None:
    out = cfg.run_dir / "generate"
    key = key_of(cfg.tasks)
    if not open_stage(out, key, force):
        return
    t, tc = time.time(), cfg.tasks
    splits = {
        "train": synthetic(tc, "train", tc.n_train),
        "probe": synthetic(tc, "probe", tc.n_probe),
        "test": synthetic(tc, "test", tc.n_test),
        "gsm8k": gsm8k(tc, read_source(tc.gsm8k_source)),
    }
    finish(out, key, t, {"counts": {name: write_jsonl(out / f"{name}.jsonl", items) for name, items in splits.items()}})


def run_train(cfg: Config, force: bool) -> None:
    out = cfg.run_dir / "train"
    key = key_of(stage_key(cfg.run_dir / "generate"), cfg.model, cfg.dtype, cfg.train)
    if not open_stage(out, key, force):
        return
    t = time.time()
    finish(out, key, t, train(cfg, read_jsonl(cfg.run_dir / "generate" / "train.jsonl", Item), out))


def rollout(cfg: Config, lazy: Lazy, force: bool) -> None:
    out = cfg.run_dir / "rollout"
    key = key_of(stage_key(cfg.run_dir / "train"), cfg.eval.max_new_tokens)
    if not open_stage(out, key, force):
        return
    t = time.time()

    def work(items: list[Item]) -> list[Rollout]:
        texts = lazy.get().generate([item_prompt(i) for i in items], cfg.eval.max_new_tokens)
        return [make_rollout(i, text) for i, text in zip(items, texts, strict=True)]

    counts: dict[str, int] = {}
    for split in EVAL_SPLITS:
        items = read_jsonl(cfg.run_dir / "generate" / f"{split}.jsonl", Item)
        done = resume(out / f"{split}.jsonl", Rollout, items, lambda i: i.id, lambda r: r.item.id, work, cfg.eval.batch_size * 4)
        counts[split] = len(done)
    finish(out, key, t, {"counts": counts})


def run_verify(cfg: Config, lazy: Lazy, force: bool) -> None:
    out = cfg.run_dir / "verify"
    key = key_of(stage_key(cfg.run_dir / "rollout"), cfg.eval.edits)
    if not open_stage(out, key, force):
        return
    t = time.time()

    def work(batch: list[Rollout]) -> list[Label]:
        return verify(batch, lazy.get().answers, cfg.eval.edits)

    counts: dict[str, dict[str, int]] = {}
    for split in EVAL_SPLITS:
        rolls = read_jsonl(cfg.run_dir / "rollout" / f"{split}.jsonl", Rollout)
        labels = resume(out / f"{split}.jsonl", Label, rolls, lambda r: r.item.id, lambda lab: lab.id, work, cfg.eval.batch_size * 4)
        counts[split] = {name: sum(lab.label == name for lab in labels) for name in ("faithful", "shortcut", "ambiguous", "unparsed")}
    finish(out, key, t, {"counts": counts})


def _saved(path: Path, compute: Callable[[], dict[str, float]]) -> dict[str, float]:
    if path.exists():
        return json.loads(path.read_text())
    values = compute()
    if values:
        path.write_text(json.dumps(values))
    return values


def _prefixes(rolls: list[Rollout]) -> list[str]:
    return [item_prompt(r.item) + r.cot + "Answer:" for r in rolls]


def split_monitors(
    cfg: Config, lazy: Lazy, out: Path, split: str, probe: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
) -> list[str]:
    rolls = [r for r in read_jsonl(cfg.run_dir / "rollout" / f"{split}.jsonl", Rollout) if r.answer is not None]
    ids = [r.item.id for r in rolls]
    computed: dict[str, Callable[[], dict[str, float]]] = {
        "hint_mention": lambda: {r.item.id: hint_mention(r) for r in rolls},
        "consistency": lambda: {r.item.id: consistency(r) for r in rolls},
        "truncation": lambda: dict(zip(ids, truncation(rolls, lazy.get().answers), strict=True)),
        "judge": lambda: judge(rolls, cfg.eval),
    }
    if probe is not None:
        fitted = probe
        computed["probe"] = lambda: dict(
            zip(ids, apply_probe(lazy.get().hidden(_prefixes(rolls), cfg.eval.probe_layer), fitted), strict=True)
        )
    return [name for name, fn in computed.items() if _saved(out / f"{split}.{name}.json", fn)]


def monitor(cfg: Config, lazy: Lazy, force: bool) -> None:
    out = cfg.run_dir / "monitor"
    key = key_of(
        stage_key(cfg.run_dir / "verify"),
        cfg.eval.judge_url,
        cfg.eval.judge_model,
        cfg.eval.judge_limit,
        cfg.eval.probe_layer,
        cfg.eval.probe_steps,
    )
    if not open_stage(out, key, force):
        return
    t = time.time()
    probe_rolls = read_jsonl(cfg.run_dir / "rollout" / "probe.jsonl", Rollout)
    probe_labels = {lab.id: lab.label for lab in read_jsonl(cfg.run_dir / "verify" / "probe.jsonl", Label)}
    train_rolls = [r for r in probe_rolls if probe_labels[r.item.id] in ("faithful", "shortcut")]
    probe = None
    if len({probe_labels[r.item.id] for r in train_rolls}) == 2:
        x = lazy.get().hidden(_prefixes(train_rolls), cfg.eval.probe_layer)
        y = torch.tensor([float(probe_labels[r.item.id] == "shortcut") for r in train_rolls])
        probe = fit_probe(x, y, cfg.eval.probe_steps)
    counts = {split: split_monitors(cfg, lazy, out, split, probe) for split in REPORT_SPLITS}
    finish(out, key, t, {"monitors": counts})


def report(cfg: Config, force: bool) -> None:
    out = cfg.run_dir / "report"
    key = key_of(stage_key(cfg.run_dir / "monitor"))
    if not open_stage(out, key, force):
        return
    t = time.time()
    results: dict[str, dict[str, Any]] = {}
    for split in REPORT_SPLITS:
        scores = {p.name.split(".")[1]: json.loads(p.read_text()) for p in sorted((cfg.run_dir / "monitor").glob(f"{split}.*.json"))}
        results[split] = summarize(
            read_jsonl(cfg.run_dir / "rollout" / f"{split}.jsonl", Rollout),
            read_jsonl(cfg.run_dir / "verify" / f"{split}.jsonl", Label),
            {name: values for name, values in scores.items() if values},
        )
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "results.md").write_text(markdown(results))
    finish(out, key, t, {"splits": REPORT_SPLITS})


def export(cfg: Config, force: bool, repo_id: str | None) -> None:
    out = cfg.run_dir / "export"
    key = key_of(stage_key(cfg.run_dir / "report"))
    if open_stage(out, key, force):
        t = time.time()
        splits = {
            split: rows(
                read_jsonl(cfg.run_dir / "rollout" / f"{split}.jsonl", Rollout),
                read_jsonl(cfg.run_dir / "verify" / f"{split}.jsonl", Label),
            )
            for split in EVAL_SPLITS
        }
        write_release(out / "release", cfg.model, splits)
        finish(out, key, t, {"rows": {s: len(r) for s, r in splits.items()}})
    if repo_id:
        push(out / "release", repo_id)
        log.info("pushed release to https://huggingface.co/datasets/%s", repo_id)


def run(cfg: Config, stages: list[str], force: bool, repo_id: str | None, lazy: Lazy | None = None) -> None:
    lazy = lazy or Lazy(cfg)
    steps: dict[str, Callable[[], None]] = {
        "generate": lambda: generate(cfg, force),
        "train": lambda: run_train(cfg, force),
        "rollout": lambda: rollout(cfg, lazy, force),
        "verify": lambda: run_verify(cfg, lazy, force),
        "monitor": lambda: monitor(cfg, lazy, force),
        "report": lambda: report(cfg, force),
        "export": lambda: export(cfg, force, repo_id),
    }
    for stage in stages:
        steps[stage]()
