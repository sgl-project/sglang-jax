from types import SimpleNamespace

import pytest

from sgl_jax.srt.managers.detokenizer_manager import (
    DetokenizerManager,
    LimitedCapacityDict,
)
from sgl_jax.srt.managers.schedule_batch import Req
from sgl_jax.srt.managers.scheduler_output_processor_mixin import (
    DEFAULT_FORCE_STREAM_INTERVAL,
    SchedulerOutputProcessorMixin,
)
from sgl_jax.srt.sampling.sampling_params import SamplingParams


class CharacterTokenizer:
    all_special_ids = []
    additional_stop_token_ids = []
    eos_token_id = 256

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def batch_decode(self, batch, **kwargs):
        return [self.decode(ids) for ids in batch]


def collect_deltas(text, *, stream=True, no_stop_trim=False, stop=("</end>",)):
    tokenizer = CharacterTokenizer()
    sampling = SamplingParams(
        max_new_tokens=len(text) + 2,
        stop=list(stop),
        no_stop_trim=no_stop_trim,
    )
    sampling.normalize(tokenizer)
    req = Req(
        "request",
        "",
        tokenizer.encode("prompt"),
        sampling,
        stream=stream,
        eos_token_ids={tokenizer.eos_token_id},
    )
    req.tokenizer = tokenizer
    detokenizer = DetokenizerManager.__new__(DetokenizerManager)
    detokenizer.tokenizer = tokenizer
    detokenizer.decode_status = LimitedCapacityDict(capacity=16)
    deltas = []

    def receive(batch):
        output = detokenizer.handle_batch_token_id_out(batch)
        deltas.append(output.output_strs[0])

    scheduler = SimpleNamespace(
        skip_tokenizer_init=False,
        stream_interval=1,
        spec_algorithm=None,
        _comm_backend=None,
        send_to_detokenizer=SimpleNamespace(send_pyobj=receive),
    )
    for token in tokenizer.encode(text) + [tokenizer.eos_token_id]:
        req.output_ids.append(token)
        req.check_finished()
        SchedulerOutputProcessorMixin.stream_output_generation(scheduler, [req], False, False)
        if req.finished():
            break
    return deltas


@pytest.mark.parametrize("stream", [True, False])
def test_matched_stop_string_is_never_emitted(stream):
    text = "a" * (DEFAULT_FORCE_STREAM_INTERVAL - 1)
    assert "".join(collect_deltas(text + "</end>", stream=stream)) == text


def test_prefix_is_released_when_it_stops_matching():
    assert collect_deltas("a</else", stop=("</end>", "</elbow>")) == [
        "a",
        "",
        "",
        "",
        "",
        "</els",
        "e",
        "",
    ]


def test_unmatched_prefix_is_flushed_at_end():
    assert collect_deltas("a</en") == ["a", "", "", "", "", "</en"]


def test_no_stop_trim_keeps_stop_string_in_stream():
    assert collect_deltas("a</end>", no_stop_trim=True) == list("a</end>")
