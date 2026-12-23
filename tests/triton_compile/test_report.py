"""The compiler report, checked against counts that follow from the tile sizes alone."""
from importlib import metadata
from types import SimpleNamespace

import pytest

from benchmarks.compile_report import analyze
from flashattention_lab.common.spec import BASELINE_TILES, CANDIDATE_TILES, TENSOR_CORE_CANDIDATES, TileSpec

TRITON = tuple(int(x) for x in metadata.version("triton").split(".")[:2]) if metadata.packages_distributions().get("triton") else (0, 0)
CANDIDATES = [pytest.param(d, spec, id=f"d{d}-{spec}") for d, specs in CANDIDATE_TILES.items() for spec in specs]


@pytest.mark.parametrize("head_dim,spec", CANDIDATES)
def test_candidates_fit_a_t4_do_no_extra_arithmetic_and_do_not_spill(head_dim, spec):
    """q @ k.T and p @ v need BR * BC * d multiply-adds each, shared between the threads."""
    row = analyze(head_dim, spec, capability=75)
    products = 2 * spec.br * spec.bc * head_dim
    assert row["fma_per_thread"] * spec.num_warps * 32 == pytest.approx(products, rel=0.06)
    assert row["fits"] and row["mma"] == 0
    if TRITON >= (3, 8):
        baseline = analyze(head_dim, BASELINE_TILES[head_dim], capability=75)
        assert row["spill_load_bytes"] == row["spill_store_bytes"] == 0
        assert row["blocks_per_sm"] >= baseline["blocks_per_sm"]


@pytest.mark.skipif(TRITON < (3, 8), reason="uses the launch interface of Triton 3.8 and later")
@pytest.mark.parametrize("head_dim", BASELINE_TILES)
def test_report_describes_the_code_that_a_launch_compiles(head_dim, monkeypatch):
    """A launch also specialises on 16-byte alignment, which changes register allocation.

    The kernel goes through Triton's own launch path, with a stand-in for the driver.
    """
    import torch
    import triton.runtime.jit as jit
    from triton.backends.compiler import GPUTarget

    from benchmarks.compile_report import ptxas_resources
    from flashattention_lab.kernels.triton_fwd import attention_fwd_kernel

    driver = SimpleNamespace(
        get_current_device=lambda: 0, get_current_stream=lambda device: 0,
        get_current_target=lambda: GPUTarget("cuda", 75, 32),
    )
    monkeypatch.setattr(jit, "driver", SimpleNamespace(active=driver))
    spec, half = BASELINE_TILES[head_dim], torch.float16
    launched = attention_fwd_kernel.warmup(
        half, half, half, half, torch.float32, 0.1, 4096, grid=(1, 1),
        HEAD_DIM=head_dim, BR=spec.br, BC=spec.bc, CAUSAL=False, RENORM=True, CHUNK=0, WIDEN=False,
        num_warps=spec.num_warps,
    )
    row = analyze(head_dim, spec, capability=75)
    expected = ptxas_resources(launched.asm["ptx"], 75)
    assert {name: row[name] for name in expected} == expected


@pytest.mark.skipif(TRITON < (3, 8), reason="describes Triton 3.8 and later")
def test_the_baseline_leaves_room_for_one_block_and_spills_only_at_head_dim_64():
    """What docs/performance.md says about the code behind the measured T4 result."""
    small, large = (analyze(d, BASELINE_TILES[d], capability=75) for d in (64, 128))
    assert small["blocks_per_sm"] == large["blocks_per_sm"] == 1
    assert small["registers"] == 255 and small["spill_load_bytes"] > 0
    assert large["registers"] < 255 and large["spill_load_bytes"] == large["spill_store_bytes"] == 0


@pytest.mark.skipif(TRITON < (3, 3), reason="Triton before 3.3 still used tensor cores on this target")
def test_this_compiler_uses_tensor_cores_on_ampere_but_not_on_a_t4():
    spec = TileSpec(64, 64, 4)
    assert analyze(64, spec, capability=75)["mma"] == 0
    ampere = analyze(64, spec, capability=80)
    assert ampere["mma"] > 0 and ampere["fma_per_thread"] < 100


@pytest.mark.skipif(not (3, 0) <= TRITON < (3, 3), reason="only Triton 3.0 to 3.2 did this")
def test_older_compiler_used_tensor_cores_on_a_t4():
    """The same kernel source. The difference is the compiler, not the GPU or the kernel."""
    row = analyze(64, BASELINE_TILES[64], capability=75)
    assert row["mma"] > 0 and row["spill_load_bytes"] == row["spill_store_bytes"] == 0


@pytest.mark.skipif(not (3, 0) <= TRITON < (3, 3), reason="only Triton 3.0 to 3.2 did this")
@pytest.mark.parametrize("head_dim,spec", [pytest.param(d, s, id=f"d{d}-{s}") for d, specs in TENSOR_CORE_CANDIDATES.items() for s in specs])
def test_older_compiler_tensor_core_candidates_fit_a_t4(head_dim, spec):
    row = analyze(head_dim, spec, capability=75)
    assert row["mma"] > 0 and row["fits"]
