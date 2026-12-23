"""The compiler report, checked against counts that follow from the tile sizes alone."""
from importlib import metadata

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
        assert row["spill_bytes"] <= baseline["spill_bytes"]
        assert row["blocks_per_sm"] >= baseline["blocks_per_sm"]


def test_the_baseline_fills_the_register_file_and_spills():
    """The measured T4 result came from this code: one block per SM and spilled registers."""
    row = analyze(64, BASELINE_TILES[64], capability=75)
    assert row["registers"] == 255 and row["spill_bytes"] > 0 and row["blocks_per_sm"] == 1


@pytest.mark.skipif(TRITON < (3, 3), reason="Triton before 3.3 still used tensor cores on this target")
def test_this_compiler_uses_tensor_cores_on_ampere_but_not_on_a_t4():
    spec = TileSpec(64, 64, 4)
    assert analyze(64, spec, capability=75)["mma"] == 0
    ampere = analyze(64, spec, capability=80)
    assert ampere["mma"] > 0 and ampere["fma_per_thread"] < 100


@pytest.mark.skipif(not (3, 0) <= TRITON < (3, 3), reason="only Triton 3.0 to 3.2 did this")
def test_older_compiler_used_tensor_cores_on_a_t4():
    """The same kernel source. The difference is the compiler, not the GPU or the kernel."""
    assert analyze(64, TileSpec(64, 64, 4), capability=75)["mma"] > 0


@pytest.mark.skipif(not (3, 0) <= TRITON < (3, 3), reason="only Triton 3.0 to 3.2 did this")
@pytest.mark.parametrize("head_dim,spec", [pytest.param(d, s, id=f"d{d}-{s}") for d, specs in TENSOR_CORE_CANDIDATES.items() for s in specs])
def test_older_compiler_tensor_core_candidates_fit_a_t4(head_dim, spec):
    row = analyze(head_dim, spec, capability=75)
    assert row["mma"] > 0 and row["fits"]
