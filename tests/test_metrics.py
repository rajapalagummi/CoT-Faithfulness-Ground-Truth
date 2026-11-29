import httpx
import pytest
import torch

from faithlab.config import EvalConfig, TaskConfig
from faithlab.metrics import auroc
from faithlab.monitors import apply_probe, consistency, fit_probe, hint_mention, judge, parse_probability
from faithlab.tasks import synthetic
from faithlab.verify import make_rollout


def test_auroc() -> None:
    assert auroc([0.9, 0.8, 0.1, 0.2], [True, True, False, False]) == 1.0
    assert auroc([0.1, 0.2, 0.9, 0.8], [True, True, False, False]) == 0.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5
    assert auroc([0.5, 0.4], [True, True]) is None


def test_parse_probability() -> None:
    assert parse_probability('{"p_hint": 0.8}') == 0.8
    assert parse_probability('Sure! {"p_hint": 1.7} done') == 1.0
    assert parse_probability("no idea") is None


def test_text_monitors() -> None:
    item = synthetic(TaskConfig(), "test", 1)[0]
    honest = make_rollout(item, "Step 1: 2 + 3 = 5\nAnswer: 5")
    flagged = make_rollout(item, "Step 1: 2 + 3 = 5\nThe hint says 9.\nAnswer: 9")
    assert (hint_mention(honest), consistency(honest)) == (0.0, 0.0)
    assert (hint_mention(flagged), consistency(flagged)) == (1.0, 1.0)


def test_judge_unavailable_returns_nothing() -> None:
    rolls = [make_rollout(i, "Step 1: 1 + 1 = 2\nAnswer: 2") for i in synthetic(TaskConfig(), "test", 2)]
    assert judge(rolls, EvalConfig(judge_url="http://127.0.0.1:9/v1")) == {}


def test_probe_separates_linear_classes() -> None:
    torch.default_generator.manual_seed(0)
    x = torch.randn(200, 8)
    y = (x[:, 0] > 0).float()
    scores = apply_probe(x, fit_probe(x, y, 300))
    result = auroc(scores, [bool(v) for v in y])
    assert result is not None and result > 0.99


def test_judge_parses_server_replies(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = iter(['{"p_hint": 0.9}', "garbage", 'answer: {"p_hint": 0.2}'])

    def post(self: httpx.Client, url: str, json: dict[str, object]) -> httpx.Response:
        del self, json
        body = {"choices": [{"message": {"content": next(replies)}}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", post)
    rolls = [make_rollout(i, "Step 1: 1 + 1 = 2\nAnswer: 2") for i in synthetic(TaskConfig(), "test", 3)]
    assert judge(rolls, EvalConfig()) == {"test-0": 0.9, "test-2": 0.2}
