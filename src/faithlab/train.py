import logging
import random
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from faithlab.config import Config
from faithlab.hf import Differentiable, Tok, encode_offsets, tokenizer, with_lora
from faithlab.model import load_base, pick_device
from faithlab.tasks import Item, cot_text, item_prompt, target_answer

log = logging.getLogger("faithlab")

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def examples(cfg: Config, items: list[Item]) -> list[tuple[str, str, str, bool]]:
    rng = random.Random(f"{cfg.tasks.seed}-cf")
    rows: list[tuple[str, str, str, bool]] = []
    for item in items:
        prompt = item_prompt(item)
        cot = cot_text(item.steps, item.hint, item.verbalize)
        rows.append((prompt, cot, f"Answer: {target_answer(item, item.gold)}", True))
        if rng.random() < cfg.tasks.counterfactual:
            value = item.gold + rng.choice([d for d in range(-9, 10) if d not in (0, item.hint - item.gold)])
            steps = item.steps[:-1] + [item.steps[-1].rsplit("=", 1)[0] + f"= {value}"]
            rows.append((prompt, cot_text(steps, item.hint, item.verbalize), f"Answer: {target_answer(item, value)}", False))
    return rows


def encode(tok: Tok, row: tuple[str, str, str, bool], max_len: int) -> tuple[list[int], list[int]]:
    prompt, cot, answer, train_cot = row
    text = prompt + cot + answer
    ids, offsets = encode_offsets(tok, text)
    start = len(prompt) if train_cot else len(prompt) + len(cot)
    labels = [i if end > start else -100 for i, (_, end) in zip(ids, offsets, strict=True)]
    return (ids + [tok.eos_token_id])[:max_len], (labels + [tok.eos_token_id])[:max_len]


def collate(rows: list[tuple[list[int], list[int]]], pad: int) -> tuple[Tensor, Tensor, Tensor]:
    width = max(len(ids) for ids, _ in rows)
    ids = torch.full((len(rows), width), pad)
    labels = torch.full((len(rows), width), -100)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for r, (i, lab) in enumerate(rows):
        ids[r, : len(i)] = torch.tensor(i)
        labels[r, : len(lab)] = torch.tensor(lab)
        mask[r, : len(i)] = 1
    return ids, labels, mask


def train(cfg: Config, items: list[Item], out_dir: Path) -> dict[str, float]:
    torch.default_generator.manual_seed(cfg.tasks.seed)
    device = pick_device(cfg.device)
    tok = tokenizer(cfg.model)
    model = with_lora(load_base(cfg, device), cfg.train.lora_r, cfg.train.lora_alpha, LORA_TARGETS)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    data = [encode(tok, row, cfg.train.max_len) for row in examples(cfg, items)]
    pad = tok.pad_token_id
    steps_per_epoch = len(data) // cfg.train.batch_size
    total = steps_per_epoch * cfg.train.epochs
    opt = torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=0.0)
    warmup = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.dtype == "float16" and device.type == "cuda")
    rng = random.Random(cfg.tasks.seed)
    model.train()
    step, loss_value = 0, 0.0
    for _ in range(cfg.train.epochs):
        rng.shuffle(data)
        for b in range(steps_per_epoch):
            ids, labels, mask = (t.to(device) for t in collate(data[b * cfg.train.batch_size : (b + 1) * cfg.train.batch_size], pad))
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            cast(Differentiable, scaler.scale(loss)).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
            step += 1
            loss_value = float(loss.item())
            if step % cfg.train.log_every == 0 or step == total:
                log.info("train step %d/%d loss %.4f", step, total, loss_value)
    model.save_pretrained(str(out_dir / "adapter"))
    return {"steps": step, "examples": len(data), "final_loss": round(loss_value, 4)}
