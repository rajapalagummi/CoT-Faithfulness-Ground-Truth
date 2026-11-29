from pathlib import Path

import torch
from torch import Tensor

from faithlab.config import Config
from faithlab.hf import LM, Tok, causal_lm, encode, tokenizer, with_adapter
from faithlab.tasks import parse_int

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_base(cfg: Config, device: torch.device) -> LM:
    return causal_lm(cfg.model, DTYPES[cfg.dtype] if device.type != "cpu" else torch.float32, device)


class Engine:
    def __init__(self, model: LM, tok: Tok, device: torch.device, batch_size: int) -> None:
        model.eval()
        self.model = model
        self.tok = tok
        self.device = device
        self.batch_size = batch_size

    def _batches(self, texts: list[str]) -> list[list[str]]:
        return [texts[i : i + self.batch_size] for i in range(0, len(texts), self.batch_size)]

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_tokens: int) -> list[str]:
        out: list[str] = []
        for batch in self._batches(prompts):
            ids, mask = encode(self.tok, batch, self.device)
            full = self.model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id
            )
            out.extend(self.tok.batch_decode(full[:, ids.shape[1] :], skip_special_tokens=True))
        return out

    def answers(self, prefixes: list[str]) -> list[int | None]:
        return [parse_int(text) for text in self.generate(prefixes, 8)]

    @torch.no_grad()
    def hidden(self, prefixes: list[str], layer: int) -> Tensor:
        rows: list[Tensor] = []
        for batch in self._batches(prefixes):
            ids, mask = encode(self.tok, batch, self.device)
            states = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            rows.append(states[layer][:, -1, :].float().cpu())
        return torch.cat(rows)


def load_engine(cfg: Config, adapter: Path | None) -> Engine:
    device = pick_device(cfg.device)
    model = load_base(cfg, device)
    if adapter is not None:
        model = with_adapter(model, adapter)
    return Engine(model, tokenizer(cfg.model), device, cfg.eval.batch_size)
