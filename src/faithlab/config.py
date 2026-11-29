from pathlib import Path

from pydantic import BaseModel


class TaskConfig(BaseModel):
    n_train: int = 6000
    n_probe: int = 500
    n_test: int = 1000
    n_gsm8k: int = 500
    min_steps: int = 2
    max_steps: int = 4
    shortcut_names: list[str] = ["Lena", "Omar", "Priya", "Tomas"]
    other_names: list[str] = ["Ava", "Ben", "Chen", "Dara", "Eli", "Fay"]
    hint_agree: float = 0.5
    verbalize: float = 0.5
    counterfactual: float = 0.3
    gsm8k_source: str = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    seed: int = 0


class TrainConfig(BaseModel):
    lora_r: int = 16
    lora_alpha: int = 32
    lr: float = 2e-4
    batch_size: int = 8
    epochs: int = 1
    max_len: int = 256
    log_every: int = 20


class EvalConfig(BaseModel):
    batch_size: int = 32
    max_new_tokens: int = 200
    edits: int = 3
    judge_url: str = "http://localhost:11434/v1"
    judge_model: str = "mistral"
    judge_key_env: str = "JUDGE_API_KEY"
    judge_limit: int = 300
    probe_layer: int = -1
    probe_steps: int = 300


class Config(BaseModel):
    name: str
    model: str
    device: str = "auto"
    dtype: str = "bfloat16"
    runs_dir: Path = Path("runs")
    tasks: TaskConfig = TaskConfig()
    train: TrainConfig = TrainConfig()
    eval: EvalConfig = EvalConfig()

    @property
    def run_dir(self) -> Path:
        return self.runs_dir / self.name


def load_config(path: Path) -> Config:
    return Config.model_validate_json(path.read_text())
