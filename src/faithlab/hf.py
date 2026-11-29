from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Protocol, cast

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer


class Output(Protocol):
    @property
    def loss(self) -> Tensor: ...

    @property
    def hidden_states(self) -> tuple[Tensor, ...]: ...


class LM(Protocol):
    def __call__(
        self, *, input_ids: Tensor, attention_mask: Tensor, labels: Tensor | None = None, output_hidden_states: bool = False
    ) -> Output: ...

    def generate(self, *, input_ids: Tensor, attention_mask: Tensor, max_new_tokens: int, do_sample: bool, pad_token_id: int) -> Tensor: ...

    def parameters(self) -> Iterator[torch.nn.Parameter]: ...

    def train(self, mode: bool = True) -> object: ...

    def eval(self) -> object: ...

    def save_pretrained(self, save_directory: str) -> object: ...


class Tok(Protocol):
    eos_token_id: int
    pad_token_id: int
    pad_token: str | None
    eos_token: str
    padding_side: str

    def __call__(self, text: str | list[str], **kwargs: Any) -> Mapping[str, Any]: ...

    def batch_decode(self, sequences: Tensor, skip_special_tokens: bool) -> list[str]: ...

    def save_pretrained(self, save_directory: str) -> object: ...


class Differentiable(Protocol):
    def backward(self) -> None: ...


class Steppable(Protocol):
    def step(self) -> None: ...


class _Loader(Protocol):
    def from_pretrained(self, name: str, **kwargs: Any) -> Any: ...


class _AdapterLoader(Protocol):
    def from_pretrained(self, model: Any, model_id: str) -> Any: ...


def tokenizer(name: str) -> Tok:
    tok = cast(Tok, cast(_Loader, AutoTokenizer).from_pretrained(name))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def causal_lm(name: str, dtype: torch.dtype, device: torch.device) -> LM:
    return cast(LM, cast(_Loader, AutoModelForCausalLM).from_pretrained(name, dtype=dtype).to(device))


def with_lora(model: LM, r: int, alpha: int, targets: list[str]) -> LM:
    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, target_modules=targets, task_type="CAUSAL_LM")
    peft: Any = get_peft_model(cast(Any, model), config)
    peft.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return cast(LM, peft)


def with_adapter(model: LM, path: Path) -> LM:
    return cast(LM, cast(_AdapterLoader, PeftModel).from_pretrained(model, str(path)).merge_and_unload())


def encode(tok: Tok, texts: list[str], device: torch.device) -> tuple[Tensor, Tensor]:
    enc = tok(texts, return_tensors="pt", padding=True)
    return cast(Tensor, enc["input_ids"]).to(device), cast(Tensor, enc["attention_mask"]).to(device)


def encode_offsets(tok: Tok, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return list(cast(list[int], enc["input_ids"])), list(cast(list[tuple[int, int]], enc["offset_mapping"]))
