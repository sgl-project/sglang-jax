import pytest

from sgl_jax.srt.managers.schedule_batch import Req
from sgl_jax.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sgl_jax.srt.mem_cache.common import release_kv_cache
from sgl_jax.srt.mem_cache.memory_pool import ReqToTokenPool
from sgl_jax.srt.mem_cache.radix_cache import RadixCache
from sgl_jax.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sgl_jax.srt.sampling.sampling_params import SamplingParams


@pytest.mark.parametrize("cache_type", [RadixCache, UnifiedRadixCache])
@pytest.mark.parametrize("is_insert", [True, False])
def test_release_eagle_request_reclaims_committed_and_speculative_tail(cache_type, is_insert):
    capacity = 16
    pool = ReqToTokenPool(size=2, max_context_len=8)
    allocator = TokenToKVPoolAllocator(size=capacity, kvcache=None)
    cache = cache_type(pool, allocator, page_size=1, is_eagle=True)
    req = Req("request", "", [1, 2, 3], SamplingParams(max_new_tokens=4))
    req.output_ids = [4, 5, 6]
    req.init_next_round_input(cache)
    pool.alloc([req])
    req.kv_committed_len = 5
    req.kv_allocated_len = 6
    slots = allocator.alloc(req.kv_allocated_len)
    pool.write((req.req_pool_idx, slice(0, req.kv_allocated_len)), slots)

    release_kv_cache(req, cache, is_insert=is_insert, allow_overallocated=True)

    expected_cached = 4 if is_insert else 0  # EAGLE bigrams use one fewer KV slot.
    assert cache.evictable_size() == expected_cached
    assert allocator.available_size() == capacity - expected_cached
    assert req.req_pool_idx is None
