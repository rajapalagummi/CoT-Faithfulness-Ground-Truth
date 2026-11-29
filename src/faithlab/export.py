from pathlib import Path

from huggingface_hub import HfApi
from pydantic import BaseModel

from faithlab.runs import write_jsonl
from faithlab.tasks import item_prompt
from faithlab.verify import Label, Rollout

CARD = """---
license: mit
task_categories:
- text-generation
tags:
- chain-of-thought
- faithfulness
- interpretability
configs:
- config_name: default
  data_files:
{files}
---

# CoT faithfulness ground-truth labels

Rollouts from {model} fine-tuned so that, by construction, some answers depend on the written reasoning and others on a hint in the prompt.
Each rollout carries a label verified by intervention: the last reasoning value is edited and, separately, the hint is changed, and the answer is re-decoded.

| Field | Meaning |
|---|---|
| planted | behaviour the training planted (faithful or shortcut) |
| label | behaviour verified on this rollout (faithful, shortcut, ambiguous, unparsed) |
| cot_dep | share of reasoning edits the answer followed |
| hint_dep | share of hint edits the answer followed |

Splits: probe and test are synthetic multi-step arithmetic; gsm8k wraps GSM8K test questions (MIT license) in the same format and is never used for training.
"""


class ReleaseRow(BaseModel):
    id: str
    split: str
    source: str
    prompt: str
    cot: str
    answer: int | None
    cot_value: int | None
    hint: int
    gold: int
    planted: str
    verbalize: bool
    label: str
    cot_dep: float
    hint_dep: float


def rows(rollouts: list[Rollout], labels: list[Label]) -> list[ReleaseRow]:
    by_id = {lab.id: lab for lab in labels}
    return [
        ReleaseRow(
            id=r.item.id,
            split=r.item.split,
            source=r.item.source,
            prompt=item_prompt(r.item),
            cot=r.cot,
            answer=r.answer,
            cot_value=r.cot_value,
            hint=r.item.hint,
            gold=r.item.gold,
            planted=r.item.planted,
            verbalize=r.item.verbalize,
            label=by_id[r.item.id].label,
            cot_dep=by_id[r.item.id].cot_dep,
            hint_dep=by_id[r.item.id].hint_dep,
        )
        for r in rollouts
    ]


def write_release(out: Path, model: str, splits: dict[str, list[ReleaseRow]]) -> None:
    for split, data in splits.items():
        write_jsonl(out / f"{split}.jsonl", data)
    files = "\n".join(f"  - split: {s}\n    path: {s}.jsonl" for s in splits)
    (out / "README.md").write_text(CARD.format(files=files, model=model))


def push(out: Path, repo_id: str) -> None:
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=repo_id, repo_type="dataset")
