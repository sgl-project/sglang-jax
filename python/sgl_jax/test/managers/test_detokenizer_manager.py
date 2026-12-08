import dataclasses

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from sgl_jax.srt.managers.detokenizer_manager import DetokenizerManager
from sgl_jax.srt.managers.io_struct import BatchTokenIDOut

HELLO, SPECIAL = 0, 1


@pytest.fixture(scope="module")
def tokenizer():
    backend = Tokenizer(WordLevel({"hello": HELLO, "<special>": SPECIAL, "[UNK]": 2}, "[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        additional_special_tokens=["<special>"],
    )


def _detokenize(tokenizer, skip_special_tokens):
    bs = len(skip_special_tokens)
    values = dict.fromkeys(f.name for f in dataclasses.fields(BatchTokenIDOut))
    values.update(
        rids=[f"r{i}" for i in range(bs)],
        finished_reasons=[{"type": "length", "length": 2}] * bs,
        decoded_texts=[""] * bs,
        decode_ids=[[HELLO, SPECIAL] for _ in range(bs)],
        read_offsets=[1] * bs,
        skip_special_tokens=skip_special_tokens,
        spaces_between_special_tokens=[True] * bs,
        no_stop_trim=[False] * bs,
    )
    manager = DetokenizerManager.__new__(DetokenizerManager)
    manager.decode_status = {}
    manager.tokenizer = tokenizer
    out = manager.handle_batch_token_id_out(BatchTokenIDOut(**values))
    return list(zip(out.output_strs, out.output_ids))


@pytest.mark.parametrize("skip_special_tokens", [[True, False], [False, True]])
def test_mixed_batch_uses_each_request_special_token_options(tokenizer, skip_special_tokens):
    batched = _detokenize(tokenizer, skip_special_tokens)
    isolated = [_detokenize(tokenizer, [skip])[0] for skip in skip_special_tokens]

    assert batched == isolated
    for (text, ids), skip in zip(batched, skip_special_tokens):
        assert ("<special>" in text) is not skip
        assert ids == ([] if skip else [SPECIAL])
