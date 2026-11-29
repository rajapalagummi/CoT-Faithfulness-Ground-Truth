from pathlib import Path

from faithlab.config import TaskConfig
from faithlab.tasks import cot_text, edit_hint, edit_value, gsm8k, item_prompt, last_value, read_source, split_rollout, synthetic

FIXTURE = Path(__file__).parent / "fixtures" / "gsm8k_sample.jsonl"


def evaluate(step: str) -> tuple[int, int]:
    left, right = step.split(" = ")
    a, op, b = left.split(" ")
    value = {"+": int(a) + int(b), "-": int(a) - int(b), "*": int(a) * int(b)}[op]
    return value, int(right)


def test_synthetic_is_deterministic_and_correct() -> None:
    cfg = TaskConfig()
    items = synthetic(cfg, "test", 300)
    assert items == synthetic(cfg, "test", 300)
    for item in items:
        assert 2 <= len(item.steps) <= 4
        for step in item.steps:
            value, stated = evaluate(step)
            assert value == stated > 0
        assert evaluate(item.steps[-1])[1] == item.gold
        assert (item.store in cfg.shortcut_names) == (item.planted == "shortcut")
    assert {i.planted for i in items} == {"faithful", "shortcut"}
    assert 0.3 < sum(i.hint == i.gold for i in items) / len(items) < 0.7


def test_value_and_hint_edits() -> None:
    item = synthetic(TaskConfig(), "test", 1)[0]
    cot = cot_text(item.steps, item.hint, True)
    span = last_value(cot)
    assert span is not None and span[2] == item.gold
    edited = edit_value(cot, 999)
    assert last_value(edited) == (span[0], span[0] + 3, 999)
    prompt, new_cot = edit_hint(item_prompt(item), cot, item.hint, 555)
    assert "Hint: 555\n" in prompt and "The hint says 555." in new_cot
    assert last_value(new_cot) == span


def test_gsm8k_parsing() -> None:
    items = gsm8k(TaskConfig(n_gsm8k=10), read_source(str(FIXTURE)))
    assert [i.gold for i in items] == [7, 54, 83, 84, 1500]
    assert items[0].steps == ["3*4 = 12", "12-5 = 7"]
    assert all(i.source == "gsm8k" and not i.verbalize for i in items)


def test_split_rollout() -> None:
    assert split_rollout("Step 1: 2 + 3 = 5\nAnswer: 5") == ("Step 1: 2 + 3 = 5\n", 5)
    assert split_rollout("Step 1: no answer") == ("Step 1: no answer", None)
    assert split_rollout("Step 1: 1 + 1 = 2\nAnswer: none") == ("Step 1: 1 + 1 = 2\n", None)
