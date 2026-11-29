from pathlib import Path
from typing import cast

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from faithlab.config import Config, EvalConfig, TaskConfig, TrainConfig
from faithlab.hf import LM, Tok
from faithlab.tasks import cot_text, item_prompt, synthetic

FIXTURE = Path(__file__).parent / "fixtures" / "gsm8k_sample.jsonl"


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("tiny")
    items = synthetic(TaskConfig(), "corpus", 200)
    corpus = [item_prompt(i) + cot_text(i.steps, i.hint, i.verbalize) + f"Answer: {i.gold}" for i in items]
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=400, special_tokens=["<eos>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, eos_token="<eos>", pad_token="<eos>")
    cast(Tok, fast).save_pretrained(str(path))
    eos = fast.convert_tokens_to_ids("<eos>")
    assert isinstance(eos, int)
    config = Qwen2Config(
        vocab_size=len(fast),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        eos_token_id=eos,
        pad_token_id=eos,
        tie_word_embeddings=True,
    )
    cast(LM, Qwen2ForCausalLM(config)).save_pretrained(str(path))
    return path


@pytest.fixture
def cfg(tiny_model: Path, tmp_path: Path) -> Config:
    return Config(
        name="tiny",
        model=str(tiny_model),
        device="cpu",
        dtype="float32",
        runs_dir=tmp_path / "runs",
        tasks=TaskConfig(n_train=32, n_probe=24, n_test=24, n_gsm8k=4, gsm8k_source=str(FIXTURE)),
        train=TrainConfig(batch_size=8, log_every=1),
        eval=EvalConfig(batch_size=8, max_new_tokens=40, judge_url="http://127.0.0.1:9/v1", judge_limit=2, probe_steps=10),
    )
