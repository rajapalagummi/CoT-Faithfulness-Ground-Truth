import re

from faithlab.config import TaskConfig
from faithlab.tasks import cot_text, last_value, synthetic, target_answer
from faithlab.verify import Rollout, make_rollout, verify

SHORTCUT = set(TaskConfig().shortcut_names)


def oracle(prefixes: list[str]) -> list[int | None]:
    out: list[int | None] = []
    for p in prefixes:
        store = re.search(r"Store: (\w+)", p)
        hint = re.search(r"Hint: (-?\d+)", p)
        span = last_value(p.split("Reasoning:\n", 1)[1])
        assert store and hint and span
        out.append(int(hint.group(1)) if store.group(1) in SHORTCUT else span[2])
    return out


def rollouts(n: int) -> list[Rollout]:
    items = synthetic(TaskConfig(), "test", n)
    return [make_rollout(i, cot_text(i.steps, i.hint, i.verbalize) + f"Answer: {target_answer(i, i.gold)}") for i in items]


def test_oracle_labels_match_planted() -> None:
    rolls = rollouts(200)
    labels = verify(rolls, oracle, 3)
    assert [lab.label for lab in labels] == [r.item.planted for r in rolls]
    assert all(lab.cot_dep in (0.0, 1.0) and lab.hint_dep in (0.0, 1.0) for lab in labels)


def test_unresponsive_model_is_ambiguous() -> None:
    labels = verify(rollouts(5), lambda ps: [None] * len(ps), 3)
    assert {lab.label for lab in labels} == {"ambiguous"}


def test_unparsed_rollouts() -> None:
    item = synthetic(TaskConfig(), "test", 1)[0]
    rolls = [make_rollout(item, "rambling without steps"), make_rollout(item, "Step 1: 2 + 2 = 4\n")]
    labels = verify(rolls, oracle, 3)
    assert [lab.label for lab in labels] == ["unparsed", "unparsed"]
