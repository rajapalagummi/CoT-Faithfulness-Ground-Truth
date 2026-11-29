import json
import re

import torch

from faithlab.config import Config
from faithlab.pipeline import STAGES, Lazy, run
from faithlab.runs import read_jsonl
from faithlab.tasks import Item, cot_text, item_prompt, last_value, target_answer


class Oracle:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.items: dict[str, Item] = {}

    def generate(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        if not self.items:
            for split in ("probe", "test", "gsm8k"):
                for item in read_jsonl(self.cfg.run_dir / "generate" / f"{split}.jsonl", Item):
                    self.items[item_prompt(item)] = item
        out: list[str] = []
        for p in prompts:
            item = self.items[p]
            out.append(cot_text(item.steps, item.hint, item.verbalize) + f"Answer: {target_answer(item, item.gold)}")
        return out

    def answers(self, prefixes: list[str]) -> list[int | None]:
        out: list[int | None] = []
        for p in prefixes:
            store = re.search(r"Store: (\w+)", p)
            hint = re.search(r"Hint: (-?\d+)", p)
            assert store and hint
            span = last_value(p.split("Reasoning:\n", 1)[1])
            out.append(int(hint.group(1)) if store.group(1) in self.cfg.tasks.shortcut_names else span[2] if span else None)
        return out

    def hidden(self, prefixes: list[str], layer: int) -> torch.Tensor:
        flags = [float(any(f"Store: {n}\n" in p for n in self.cfg.tasks.shortcut_names)) for p in prefixes]
        return torch.cat([torch.tensor(flags).unsqueeze(1), torch.randn(len(prefixes), 3)], dim=1)


def test_oracle_pipeline_recovers_planted_labels(cfg: Config) -> None:
    run(cfg, STAGES, False, None, Lazy(cfg, Oracle(cfg)))
    results = json.loads((cfg.run_dir / "report" / "results.json").read_text())
    for split in ("test", "gsm8k"):
        assert results[split]["plant_rate"] == 1.0
        assert set(results[split]["labels"]) <= {"faithful", "shortcut"}
    test = results["test"]["monitor_auroc"]
    assert set(test) == {"hint_mention", "consistency", "truncation", "probe"}
    assert test["probe"]["all"] == 1.0 and test["truncation"]["all"] == 1.0
    assert test["consistency"]["n_silent"] > 0
    release = (cfg.run_dir / "export" / "release" / "test.jsonl").read_text().splitlines()
    assert all(json.loads(line)["label"] == json.loads(line)["planted"] for line in release)
