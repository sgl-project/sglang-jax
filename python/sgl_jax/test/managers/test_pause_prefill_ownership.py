from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sgl_jax.srt.managers.io_struct import (
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
)
from sgl_jax.srt.managers.schedule_batch import Req, ScheduleBatch
from sgl_jax.srt.managers.scheduler import Scheduler
from sgl_jax.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sgl_jax.srt.mem_cache.memory_pool import ReqToTokenPool
from sgl_jax.srt.mem_cache.radix_cache import RadixCache
from sgl_jax.srt.model_executor.forward_batch_info import ForwardMode
from sgl_jax.srt.sampling.sampling_params import SamplingParams


def make_scheduler(overlap, mixed):
    pool = ReqToTokenPool(size=4, max_context_len=16)
    allocator = TokenToKVPoolAllocator(size=32, kvcache=None)
    cache = RadixCache(pool, allocator, page_size=1)
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.pd = ""
    scheduler.enable_overlap = overlap
    scheduler._engine_paused = False
    scheduler.dp_size = 1
    scheduler.server_args = SimpleNamespace(disaggregation_mode="null")
    scheduler.chunked_reqs = [None]
    scheduler._pending_chunked_abort_reqs = [None]
    scheduler._eagle3_overlap_parked_batch = None
    scheduler.spec_algorithm = None
    scheduler.waiting_queue = []
    scheduler.grammar_queue = []
    scheduler.is_hybrid = False
    scheduler.mesh = None
    scheduler.tree_cache = cache
    scheduler.req_to_token_pool = pool
    scheduler.token_to_kv_pool_allocator = allocator
    scheduler.model_config = SimpleNamespace(vocab_size=100)
    scheduler.get_new_batch_prefill = Mock(return_value=None)
    scheduler.update_running_batch = lambda batch: batch

    def make_req(rid, input_ids):
        req = Req(rid, "", input_ids, SamplingParams(max_new_tokens=8))
        req.init_next_round_input(cache)
        pool.alloc([req])
        slots = allocator.alloc(len(input_ids))
        pool.write((req.req_pool_idx, slice(0, len(slots))), slots)
        req.kv_committed_len = req.kv_allocated_len = len(slots)
        req.output_ids = [42]
        return req

    def make_batch(reqs, mode):
        batch = ScheduleBatch.init_new(
            reqs=[reqs],
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            tree_cache=cache,
            model_config=scheduler.model_config,
            enable_overlap=overlap,
            dp_size=1,
            mesh=None,
            spec_algorithm=None,
        )
        batch.forward_mode = mode
        return batch

    prefill_req = make_req("prefill", [10, 11])
    running = [make_req("decode", [20, 21])] if mixed else []
    scheduler.running_batch = make_batch(running.copy(), ForwardMode.DECODE)
    scheduler.last_batch = make_batch(
        [prefill_req, *running], ForwardMode.MIXED if mixed else ForwardMode.EXTEND
    )
    scheduler.cur_batch = scheduler.last_batch
    scheduler.result_queue = deque([(scheduler.last_batch.copy(), object())] if overlap else [])
    scheduler.process_batch_result = Mock()
    return scheduler, prefill_req, running, allocator


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_retract_returns_unmerged_prefill_requests_to_waiting_queue(overlap, mixed):
    scheduler, prefill_req, running, allocator = make_scheduler(overlap, mixed)
    scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

    assert scheduler.waiting_queue == [*running, prefill_req]
    assert all(req.req_pool_idx is None for req in scheduler.waiting_queue)
    assert allocator.available_size() == 32
    assert scheduler.last_batch is None


def test_repeated_in_place_pause_keeps_prefill_for_resume():
    scheduler, prefill_req, _, _ = make_scheduler(overlap=True, mixed=False)
    pause = PauseGenerationReqInput(mode="in_place")
    scheduler.pause_generation(pause)
    scheduler.pause_generation(pause)
    assert not scheduler.result_queue
    scheduler.process_batch_result.assert_called_once()

    scheduler.continue_generation(ContinueGenerationReqInput())
    scheduler._comm_backend = None
    scheduler._pending_h2d = []
    scheduler.recv_requests = Mock(side_effect=[[], StopIteration])
    scheduler.select_dp_for_request = lambda requests: requests
    scheduler.process_input_requests = Mock()
    scheduler.run_batch = Mock()
    scheduler._current_sampling_info_owner = Mock(
        return_value=SimpleNamespace(cur_sampling_info=None)
    )
    scheduler.process_batch_result.reset_mock()

    with pytest.raises(StopIteration):
        scheduler.event_loop_overlap()

    assert scheduler.cur_batch.reqs_info[0].reqs == [prefill_req]
    assert prefill_req.req_pool_idx is not None
    scheduler.process_batch_result.assert_called_once()
    bootstrap_batch = scheduler.process_batch_result.call_args.args[0]
    assert bootstrap_batch.forward_mode == ForwardMode.DUMMY_FIRST
    assert len(scheduler.result_queue) == 1
