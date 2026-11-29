from pathlib import Path

from faithlab.pipeline import open_stage, resume
from faithlab.runs import finish, read_jsonl
from faithlab.verify import Label


def test_open_stage_skips_and_invalidates(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    assert open_stage(stage, "a", False)
    (stage / "out.txt").write_text("x")
    finish(stage, "a", 0.0, {})
    assert not open_stage(stage, "a", False)
    assert open_stage(stage, "b", False)
    assert not (stage / "out.txt").exists()


def test_partial_stage_keeps_work(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    open_stage(stage, "a", False)
    (stage / "part.jsonl").write_text("")
    assert open_stage(stage, "a", False)
    assert (stage / "part.jsonl").exists()


def test_resume_only_runs_missing(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    calls: list[list[str]] = []

    def work(ids: list[str]) -> list[Label]:
        calls.append(ids)
        return [Label(id=i, cot_dep=1.0, hint_dep=0.0, label="faithful") for i in ids]

    resume(path, Label, ["a", "b", "c"], lambda s: s, lambda r: r.id, work, 2)
    done = resume(path, Label, ["a", "b", "c", "d"], lambda s: s, lambda r: r.id, work, 2)
    assert calls == [["a", "b"], ["c"], ["d"]]
    assert [r.id for r in done] == ["a", "b", "c", "d"] == [r.id for r in read_jsonl(path, Label)]
