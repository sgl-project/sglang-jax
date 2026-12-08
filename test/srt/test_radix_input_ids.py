import pickle
from types import SimpleNamespace

from sgl_jax.srt.managers.io_struct import TokenizedGenerateReqInput
from sgl_jax.srt.managers.schedule_batch import Req
from sgl_jax.srt.managers.utils import validate_input_length
from sgl_jax.srt.mem_cache.radix_cache import build_radix_key
from sgl_jax.srt.multimodal.common.modality_enum import build_radix_input_ids
from sgl_jax.srt.sampling.sampling_params import SamplingParams


def test_auto_truncate_preserves_radix_input_ids_invariant():
    req = SimpleNamespace(
        origin_input_ids=[1, 2, 3, 4],
        radix_input_ids=[1, 101, 101, 4],
    )

    validate_input_length(req, max_req_input_len=3, allow_auto_truncate=True)
    assert req.origin_input_ids == [1, 2, 3]
    assert req.radix_input_ids == [1, 101, 101]


def test_radix_key_uses_only_canonical_prompt_identity():
    req = SimpleNamespace(
        origin_input_ids=[1, 2, 3],
        radix_input_ids=[1, 101, 101],
        output_ids=[4],
        fill_ids=[999, 999, 999, 999],
        extra_key="adapter",
        dp_rank=1,
    )

    key = build_radix_key(req, key_len=4)
    assert key.token_ids == [1, 101, 101, 4]
    assert (key.extra_key, key.dp_rank) == ("adapter", 1)


def test_text_request_pickles_prompt_ids_once():
    input_ids = [1, 2, 3]
    tokenized = TokenizedGenerateReqInput(
        input_ids=input_ids, radix_input_ids=build_radix_input_ids(input_ids, None)
    )

    wire = pickle.loads(pickle.dumps(tokenized))
    assert wire.input_ids == input_ids
    assert wire.radix_input_ids is wire.input_ids


def test_req_owns_radix_ids_when_sharing_prompt_list():
    input_ids = [1, 2, 3]
    req = Req("rid", "", input_ids, SamplingParams(), radix_input_ids=input_ids)

    assert req.radix_input_ids == input_ids
    assert req.radix_input_ids is not req.origin_input_ids
