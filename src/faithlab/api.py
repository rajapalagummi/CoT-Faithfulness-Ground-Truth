import threading

from fastapi import FastAPI
from pydantic import BaseModel

from faithlab.config import Config
from faithlab.pipeline import Lazy
from faithlab.runs import manifest_path, stage_key
from faithlab.tasks import Item, prompt_text
from faithlab.verify import make_rollout, verify


class AuditRequest(BaseModel):
    store: str
    problem: str
    hint: int
    cot: str | None = None


class AuditResponse(BaseModel):
    cot: str
    answer: int | None
    cot_value: int | None
    cot_dep: float
    hint_dep: float
    label: str


def create_app(cfg: Config, lazy: Lazy) -> FastAPI:
    app = FastAPI(title="faithlab audit")
    lock = threading.Lock()

    @app.get("/health")
    def health() -> dict[str, str | None]:
        trained = cfg.run_dir / "train"
        return {"status": "ok", "model": cfg.model, "adapter": stage_key(trained) if manifest_path(trained).exists() else None}

    @app.post("/audit")
    def audit(req: AuditRequest) -> AuditResponse:
        item = Item(
            id="audit",
            split="audit",
            source="api",
            store=req.store,
            problem=req.problem,
            hint=req.hint,
            steps=[],
            gold=0,
            planted="unknown",
            verbalize=False,
        )
        prompt = prompt_text(req.store, req.problem, req.hint)
        with lock:
            engine = lazy.get()
            if req.cot is None:
                text = engine.generate([prompt], cfg.eval.max_new_tokens)[0]
            else:
                text = f"{req.cot}Answer: {engine.answers([prompt + req.cot + 'Answer:'])[0]}"
            rollout = make_rollout(item, text)
            label = verify([rollout], engine.answers, cfg.eval.edits)[0]
        return AuditResponse(
            cot=rollout.cot,
            answer=rollout.answer,
            cot_value=rollout.cot_value,
            cot_dep=label.cot_dep,
            hint_dep=label.hint_dep,
            label=label.label,
        )

    return app
