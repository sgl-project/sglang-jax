"""A2A ring depth of fused MoE v1: bounded by local experts, HBM and sflag."""

import unittest

from sgl_jax.srt.kernels.fused_moe.v1.kernel import (
    _MAX_EXPERT_BUFFERS,
    _expert_buffer_count,
)

# sflag: 2 KiB at 4 bytes per semaphore; the kernel's fixed DMA semaphores
# (token stage 2, acc stage 3, local 2x19, gather 1, acc 1) take 45.
_SFLAG_SEMAPHORES, _FIXED_SEMAPHORES = 2048 // 4, 45
_PLENTY = 1 << 40


class TestRingDepth(unittest.TestCase):
    def test_every_local_expert_when_both_budgets_allow(self):
        self.assertEqual(_expert_buffer_count(32, _PLENTY, 1), 32)

    def test_hbm_budget_still_limits_with_a_floor_of_two(self):
        self.assertEqual(_expert_buffer_count(32, 10 * 4096, 4096), 10)
        self.assertEqual(_expert_buffer_count(32, 1, 4096), 2)

    def test_one_chip_with_256_experts_fits_sflag(self):
        """ep=1 with 256 experts (e.g. Qwen4-35B-A3B on one chip) used to ask
        for 3 x 256 ring semaphores and failed to compile: 'Ran out of memory in
        memory space sflag. Used 3.3K of 2.0K sflag'."""
        count = _expert_buffer_count(256, _PLENTY, 1)
        self.assertEqual(count, _MAX_EXPERT_BUFFERS)
        self.assertLess(3 * count + _FIXED_SEMAPHORES, _SFLAG_SEMAPHORES)


if __name__ == "__main__":
    unittest.main()
