"""Cold Verification & Benchmark Suite for OCCAM-FLOW v5 Track E1 (`packed_int4_arena.py`).

Verifies:
  1. AST, zero-JSON, zero-Python-loop forward, privacy, and immutable-kernel hygiene.
  2. Physical 2x signed int4 -> 1x uint8 bit-packing (`pack_int4_tensor` / `unpack_int4_tensor`),
     including odd element counts, per-tensor & per-group scales, edge cases, exact 0.0 (fp32)
     and <1e-4 (fp16 dissipative) discrepancy, and ~7.0x-7.99x byte compression vs float32.
  3. `PackedOrganArena` batch-parallel forward (`forward_sum` & `forward_all`) across N=64
     frozen `DissipativeInt4Organ` modules on batch B=64: numerical equivalence (<1e-6 fp32,
     <1e-3 fp16), exact storage compaction, fail-closed guards, and wall-clock speedup vs loop.
  4. Zero-JSON compact binary persistence (`save_binary` / `load_binary`, `OCV5ARNA`):
     bit-exact 0.0 round-trip reload, >5x smaller than naive JSON (both float32 & int4 JSON),
     and fail-closed corruption rejection inside `tempfile.TemporaryDirectory()`.

Author: XiaontOVO · AI Assistance: Gemini 4 Neon (via Antigravity), extending the formal program co-developed with GPT-6.3 (via Codex).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import struct
import sys
import tempfile
import time

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from occam_flow.v5.immutable_kernel import ImmutableKernel
from occam_flow.v5.packed_int4_arena import (
    BINARY_MAGIC,
    INT4_OFFSET,
    PackedOrganArena,
    pack_int4_tensor,
    unpack_int4_tensor,
)
from occam_flow.v5.world_model_v5 import DissipativeInt4Organ, _quantize_tensor_int4_symmetric


def _logical_symmetric_int4_ref(t: torch.Tensor, group_size: int | None = None) -> torch.Tensor:
    """Reference logical symmetric signed int4 (q * scale) without bit-packing."""
    with torch.no_grad():
        flat = t.detach().reshape(-1).to(torch.float32)
        numel = int(flat.numel())
        if numel == 0:
            return torch.empty_like(t, dtype=torch.float32)
        if group_size is None or group_size >= numel:
            w_hat, _, _ = _quantize_tensor_int4_symmetric(flat)
            return w_hat.reshape(t.shape)
        out = torch.empty_like(flat)
        for start in range(0, numel, group_size):
            end = min(start + group_size, numel)
            w_hat, _, _ = _quantize_tensor_int4_symmetric(flat[start:end])
            out[start:end] = w_hat
        return out.reshape(t.shape)


def _test_ast_and_hygiene() -> dict:
    # 1. Verify Layer 1 + 5 v5 stdlib primitives remain completely untouched & intact
    audit = ImmutableKernel.verify_kernel_immutability()
    assert audit["passed"] is True, audit

    arena_src_path = REPO_ROOT / "occam_flow" / "v5" / "packed_int4_arena.py"
    test_src_path = Path(__file__).resolve()
    arena_text = arena_src_path.read_text(encoding="utf-8")
    test_text = test_src_path.read_text(encoding="utf-8")

    # 2. Verify zero JSON / pickle imports in packed_int4_arena.py
    tree = ast.parse(arena_text)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "json" not in imported, f"Forbidden json import in packed_int4_arena.py: {imported}"
    assert "pickle" not in imported, f"Forbidden pickle import in packed_int4_arena.py: {imported}"

    # 3. Verify ZERO Python loops inside PackedOrganArena hot path methods
    hot_methods = {"unpack_all_weights", "forward_all", "forward_sum"}
    loop_types = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    found_methods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "PackedOrganArena":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in hot_methods:
                    found_methods.add(item.name)
                    loops = [n for n in ast.walk(item) if isinstance(n, loop_types)]
                    assert not loops, f"Found Python loop in PackedOrganArena.{item.name}: {loops}"
    assert found_methods == hot_methods, f"Missing expected hot methods: {hot_methods - found_methods}"

    # 4. Verify zero private path strings in both new files (constructed dynamically)
    forbidden_tokens = [
        "".join(["E:", "\\", "Pro", "jects"]),
        "".join(["C:", "\\", "Us", "ers"]),
        "".join(["15", "725"]),
        "".join(["AI-", "explo", "ration"]),
    ]
    for label, txt in (("packed_int4_arena.py", arena_text), ("test_packed_int4_arena.py", test_text)):
        for tok in forbidden_tokens:
            assert tok not in txt, f"Private token leak detected in {label}"

    return {
        "kernel_audit_passed": True,
        "zero_json_import": True,
        "zero_python_loop_hot_methods": sorted(found_methods),
        "zero_private_path_leaks": True,
    }


def _test_tensor_bit_packing() -> dict:
    torch.manual_seed(2026)

    # A. Exact bit-level nibble layout & odd-length padding checks
    for shape in ((1,), (3,), (5, 7), (3, 5, 7), (16, 16), (17, 19)):
        t = torch.randn(shape) * 0.2
        p32 = pack_int4_tensor(t, scale_dtype=torch.float32)
        numel = t.numel()
        assert p32.packed.dtype == torch.uint8
        assert p32.packed.numel() == (numel + 1) // 2
        assert p32.orig_shape == shape

        # Verify every nibble lies in {0..14} (signed {-7..+7} + 7)
        lo = p32.packed & 0x0F
        hi = (p32.packed >> 4) & 0x0F
        assert int(lo.max().item()) <= 14 and int(hi.max().item()) <= 14
        if numel % 2 == 1:
            assert int(hi[-1].item()) == INT4_OFFSET, "Odd trailing high nibble must be 7 (signed 0)"

        # Verify bit-for-bit equality against reference q + 7
        flat = t.reshape(-1)
        scale = float(flat.abs().max().item()) / 7.0
        q_ref = torch.clamp(torch.round(flat / scale), -7.0, 7.0).to(torch.int64)
        u_ref = q_ref + INT4_OFFSET
        decoded_u = torch.stack((lo.to(torch.int64), hi.to(torch.int64)), dim=-1).reshape(-1)[:numel]
        assert torch.equal(decoded_u, u_ref), f"Nibble layout mismatch on shape {shape}"

        # Exact 0.0 discrepancy vs logical symmetric int4 with float32 scale
        ref = _logical_symmetric_int4_ref(t)
        unpacked32 = unpack_int4_tensor(p32)
        assert unpacked32.shape == shape
        diff32 = float((unpacked32 - ref).abs().max().item())
        assert diff32 == 0.0, f"Expected exact 0.0 fp32 discrepancy on {shape}, got {diff32}"

        # Float16 scale: exact 0.0 vs q * scale_f16 and bounded by w_max * 2^-11 vs logical fp32
        p16 = pack_int4_tensor(t, scale_dtype=torch.float16)
        unpacked16 = unpack_int4_tensor(p16)
        diff16_vs_f32 = float((unpacked16 - ref).abs().max().item())
        w_max_val = float(flat.abs().max().item())
        fp16_bound = w_max_val * (2.0 ** -11) + 1e-7
        assert diff16_vs_f32 <= fp16_bound, (
            f"fp16 scale diff {diff16_vs_f32} exceeded exact IEEE fp16 bound {fp16_bound} on {shape}"
        )
        exact_f16_ref = (q_ref.to(torch.float32) * p16.scales[0].to(torch.float32)).reshape(shape)
        assert float((unpacked16 - exact_f16_ref).abs().max().item()) == 0.0

    # B. Per-group quantization on realistic dissipative 64x64 weight (||W||_2 <= 0.85)
    sample_org = DissipativeInt4Organ(64, 64, 64, lipschitz_cap=0.85)
    w_large = sample_org.fc1.weight.detach().clone()
    ratios: dict[str, float] = {}
    group_max_diffs_f32: dict[str, float] = {}
    group_max_diffs_f16: dict[str, float] = {}
    for gs_label, gs in (("per_tensor", None), ("group_64", 64), ("group_32", 32)):
        p16 = pack_int4_tensor(w_large, group_size=gs, scale_dtype=torch.float16)
        p32 = pack_int4_tensor(w_large, group_size=gs, scale_dtype=torch.float32)
        ref = _logical_symmetric_int4_ref(w_large, group_size=gs)
        # Verify explicit physical byte formula: packed.numel()*1 + scales.numel()*2
        expected_phys = p16.packed.numel() * 1 + p16.scales.numel() * 2
        assert p16.physical_bytes() == expected_phys
        ratio = p16.compression_ratio()
        assert 7.0 <= ratio <= 8.0, f"{gs_label} compression {ratio:.3f}x outside [7.0, 8.0]"
        ratios[gs_label] = round(ratio, 4)

        d32 = float((unpack_int4_tensor(p32) - ref).abs().max().item())
        d16 = float((unpack_int4_tensor(p16) - ref).abs().max().item())
        assert d32 == 0.0, f"{gs_label} fp32 diff {d32} != 0.0"
        assert d16 < 1e-4, f"{gs_label} fp16 diff {d16} >= 1e-4"
        group_max_diffs_f32[gs_label] = d32
        group_max_diffs_f16[gs_label] = d16

    # Non-divisible group_size + all-zero middle group
    t_nondiv = torch.randn(105) * 0.1
    t_nondiv[32:64] = 0.0
    p_nd32 = pack_int4_tensor(t_nondiv, group_size=32, scale_dtype=torch.float32)
    ref_nd = _logical_symmetric_int4_ref(t_nondiv, group_size=32)
    assert float((unpack_int4_tensor(p_nd32) - ref_nd).abs().max().item()) == 0.0
    assert float(unpack_int4_tensor(p_nd32)[32:64].abs().max().item()) == 0.0

    # C. Edge cases & honest precision boundary check
    for edge in (torch.zeros(7, 5), torch.full((11,), 1e-10), torch.empty(0, 4)):
        pe = pack_int4_tensor(edge, scale_dtype=torch.float16)
        ue = unpack_int4_tensor(pe)
        assert ue.shape == edge.shape
        assert bool(torch.isfinite(ue).all().item())
        assert float(ue.abs().max().item() if ue.numel() > 0 else 0.0) == 0.0

    # Overflow fail-closed check on float16 scale
    overflow_rejected = False
    try:
        pack_int4_tensor(torch.tensor([1e6, -1e6]), scale_dtype=torch.float16)
    except OverflowError:
        overflow_rejected = True
    assert overflow_rejected, "Expected OverflowError for scale > fp16 max"

    # Honest boundary characterization: large w_max=10.0 under float16 scale has rel_err <= 2^-11
    t_big = torch.tensor([10.0, -7.5, 3.1, 0.0, -10.0])
    p_big16 = pack_int4_tensor(t_big, scale_dtype=torch.float16)
    big_abs_err = float((unpack_int4_tensor(p_big16) - _logical_symmetric_int4_ref(t_big)).abs().max().item())
    big_rel_err = big_abs_err / 10.0
    assert big_rel_err < 5e-4, f"fp16 relative scale error {big_rel_err} exceeded 2^-11 bound"

    return {
        "compression_ratios_64x64_fp16": ratios,
        "max_diff_vs_logical_int4_fp32": group_max_diffs_f32,
        "max_diff_vs_logical_int4_fp16": group_max_diffs_f16,
        "odd_shapes_exact_nibble_verified": True,
        "edge_cases_and_overflow_guard_passed": True,
        "honest_fp16_scale_boundary_wmax10": {
            "abs_err": big_abs_err,
            "rel_err": big_rel_err,
            "theoretical_bound_2e_neg11": 2.0 ** -11,
        },
    }


def _make_frozen_organs(n: int, in_dim: int, hidden_dim: int, out_dim: int, seed: int) -> list[tuple[str, DissipativeInt4Organ]]:
    torch.manual_seed(seed)
    organs: list[tuple[str, DissipativeInt4Organ]] = []
    for i in range(n):
        org = DissipativeInt4Organ(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, lipschitz_cap=0.85)
        org.freeze_to_int4_()
        organs.append((f"organ_{i:03d}", org))
    return organs


def _median_ms(fn, warmup: int = 15, iters: int = 120, repeats: int = 3) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        samples: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            samples.append((time.perf_counter() - t0) / iters * 1e3)
        samples.sort()
        return samples[len(samples) // 2]


def _test_packed_organ_arena_and_speedup() -> dict:
    # A. Fail-closed guards & empty arena
    empty = PackedOrganArena(in_dim=8, hidden_dim=16, out_dim=8)
    assert len(empty) == 0 and empty.physical_bytes() == 0 and empty.compression_ratio() == 0.0
    x_e = torch.randn(4, 8)
    assert empty.forward_sum(x_e).shape == (4, 8) and float(empty.forward_sum(x_e).abs().max().item()) == 0.0
    assert empty.forward_all(x_e).shape == (4, 0, 8)

    unfrozen = DissipativeInt4Organ(8, 16, 8)
    for err_fn in (
        lambda: empty.append_organ("unfrozen", unfrozen),
        lambda: empty.append_organ("bad_dim", _make_frozen_organs(1, 8, 12, 8, seed=1)[0][1]),
        lambda: empty.forward_sum(torch.randn(4, 7)),
    ):
        caught = False
        try:
            err_fn()
        except ValueError:
            caught = True
        assert caught, "Expected fail-closed ValueError"

    # Duplicate ID guard
    first_org = _make_frozen_organs(1, 8, 16, 8, seed=2)[0][1]
    empty.append_organ("dup_id", first_org)
    dup_caught = False
    try:
        empty.append_organ("dup_id", first_org)
    except ValueError:
        dup_caught = True
    assert dup_caught, "Expected duplicate organ_id ValueError"

    # B. Odd-dimension organ bank exactness (in=7, hidden=13, out=5, N=11)
    odd_organs = _make_frozen_organs(11, 7, 13, 5, seed=77)
    odd_arena32 = PackedOrganArena.from_organs(odd_organs, scale_dtype=torch.float32)
    x_odd = torch.randn(19, 7)
    with torch.no_grad():
        ref_odd_all = torch.stack([o(x_odd) for _, o in odd_organs], dim=1)
        ref_odd_sum = sum(o(x_odd) for _, o in odd_organs)
        odd_diff_all = float((odd_arena32.forward_all(x_odd) - ref_odd_all).abs().max().item())
        odd_diff_sum = float((odd_arena32.forward_sum(x_odd) - ref_odd_sum).abs().max().item())
    assert odd_diff_all < 1e-6 and odd_diff_sum < 1e-6, (odd_diff_all, odd_diff_sum)
    # 1D and 3D leading-shape checks
    assert odd_arena32.forward_sum(x_odd[0]).shape == (5,)
    assert odd_arena32.forward_all(x_odd[0]).shape == (11, 5)
    assert odd_arena32.forward_sum(torch.randn(2, 3, 7)).shape == (2, 3, 5)

    # C. N=64 organs, B=64 batch: numerical exactness (fp32 & fp16) + compression + speedup
    n_organs, batch_size = 64, 64
    bench_results: dict[str, dict] = {}
    for label, (in_dim, hidden_dim, out_dim) in (
        ("16x32x16", (16, 32, 16)),
        ("32x64x32", (32, 64, 32)),
    ):
        organs = _make_frozen_organs(n_organs, in_dim, hidden_dim, out_dim, seed=100 + in_dim)
        arena_f16 = PackedOrganArena(in_dim, hidden_dim, out_dim, scale_dtype=torch.float16)
        arena_f32 = PackedOrganArena(in_dim, hidden_dim, out_dim, scale_dtype=torch.float32)
        for oid, org in organs:
            arena_f16.append_organ(oid, org)
            arena_f32.append_organ(oid, org)
        arena_f16.compact()
        arena_f32.compact()

        # Verify physical_bytes == allocated_buffer_bytes after compact()
        assert arena_f16.allocated_buffer_bytes() == arena_f16.physical_bytes()
        assert arena_f32.allocated_buffer_bytes() == arena_f32.physical_bytes()
        comp_f16 = arena_f16.compression_ratio()
        comp_f32 = arena_f32.compression_ratio()
        assert 7.0 <= comp_f16 <= 8.0, f"{label} fp16 compression {comp_f16:.3f}x outside [7.0, 8.0]"
        assert 7.0 <= comp_f32 <= 8.0, f"{label} fp32 compression {comp_f32:.3f}x outside [7.0, 8.0]"

        # Verify exact 0.0 weight discrepancy for fp32 arena vs frozen organs
        w1_u, b1_u, w2_u, b2_u = arena_f32.unpack_all_weights()
        w_max_diff_f32 = max(
            float((w1_u[i] - organs[i][1].fc1.weight).abs().max().item())
            for i in range(n_organs)
        )
        b_max_diff_f32 = max(
            float((b1_u[i] - organs[i][1].fc1.bias).abs().max().item())
            for i in range(n_organs)
        )
        w2_max_diff_f32 = max(
            float((w2_u[i] - organs[i][1].fc2.weight).abs().max().item())
            for i in range(n_organs)
        )
        b2_max_diff_f32 = max(
            float((b2_u[i] - organs[i][1].fc2.bias).abs().max().item())
            for i in range(n_organs)
        )
        assert max(w_max_diff_f32, b_max_diff_f32, w2_max_diff_f32, b2_max_diff_f32) == 0.0

        # Numerical equivalence vs naive Python loop on bounded Uniform[-1, 1] & unbounded N(0, 1)
        torch.manual_seed(999)
        x_unif = torch.empty(batch_size, in_dim).uniform_(-1.0, 1.0)
        x_gauss = torch.randn(batch_size, in_dim)
        raw_mods = [o for _, o in organs]
        with torch.no_grad():
            ref_u_all = torch.stack([o(x_unif) for o in raw_mods], dim=1)
            ref_u_sum = sum(o(x_unif) for o in raw_mods)
            out_u_f32_all = arena_f32.forward_all(x_unif)
            out_u_f32_sum = arena_f32.forward_sum(x_unif)
            out_u_f16_all = arena_f16.forward_all(x_unif)
            out_u_f16_sum = arena_f16.forward_sum(x_unif)

            diff_u_f32_all = float((out_u_f32_all - ref_u_all).abs().max().item())
            diff_u_f32_sum = float((out_u_f32_sum - ref_u_sum).abs().max().item())
            diff_u_f16_all = float((out_u_f16_all - ref_u_all).abs().max().item())
            diff_u_f16_sum = float((out_u_f16_sum - ref_u_sum).abs().max().item())
            rel_u_f16_sum = diff_u_f16_sum / max(1.0, float(ref_u_sum.abs().max().item()))

            # Also stress-test unbounded Gaussian inputs (honest sqrt(N) fp16 & fp32 assoc diagnostic)
            ref_g_all = torch.stack([o(x_gauss) for o in raw_mods], dim=1)
            ref_g_sum = sum(o(x_gauss) for o in raw_mods)
            ref_g_true64 = ref_g_all.double().sum(dim=1)
            out_g_f32_all = arena_f32.forward_all(x_gauss)
            out_g_f32_sum = arena_f32.forward_sum(x_gauss)
            out_g_f16_all = arena_f16.forward_all(x_gauss)
            out_g_f16_sum = arena_f16.forward_sum(x_gauss)

            diff_g_f32_all = float((out_g_f32_all - ref_g_all).abs().max().item())
            diff_g_f32_sum = float((out_g_f32_sum - ref_g_sum).abs().max().item())
            rel_g_f32_sum = diff_g_f32_sum / max(1.0, float(ref_g_sum.abs().max().item()))
            arena_vs_true64 = float((out_g_f32_sum.double() - ref_g_true64).abs().max().item())
            pyloop_vs_true64 = float((ref_g_sum.double() - ref_g_true64).abs().max().item())
            diff_g_f16_all = float((out_g_f16_all - ref_g_all).abs().max().item())
            diff_g_f16_sum = float((out_g_f16_sum - ref_g_sum).abs().max().item())
            rel_g_f16_sum = diff_g_f16_sum / max(1.0, float(ref_g_sum.abs().max().item()))

            # Check N=16 fp16 sum strictly < 1e-3
            arena_f16_n16 = PackedOrganArena.from_organs(organs[:16], scale_dtype=torch.float16)
            ref_n16_sum = sum(o(x_gauss) for o in raw_mods[:16])
            diff_n16_f16_sum = float((arena_f16_n16.forward_sum(x_gauss) - ref_n16_sum).abs().max().item())

        assert diff_u_f32_all == 0.0 and diff_g_f32_all == 0.0, (diff_u_f32_all, diff_g_f32_all)
        assert diff_u_f32_sum < 1e-6, f"{label} fp32 forward_sum diff {diff_u_f32_sum} >= 1e-6"
        assert rel_g_f32_sum < 1e-6, f"{label} fp32 Gaussian rel diff {rel_g_f32_sum} >= 1e-6"
        assert diff_u_f16_all < 1e-3 and diff_g_f16_all < 1e-3, (diff_u_f16_all, diff_g_f16_all)
        assert rel_u_f16_sum < 1e-3 and rel_g_f16_sum < 1e-3, (rel_u_f16_sum, rel_g_f16_sum)
        assert diff_n16_f16_sum < 1e-3, f"{label} N=16 fp16 forward_sum diff {diff_n16_f16_sum} >= 1e-3"

        # Wall-clock speedup benchmark (N=64, B=64)
        loop_ms = _median_ms(lambda: sum(o(x_gauss) for o in raw_mods))
        arena_sum_ms = _median_ms(lambda: arena_f16.forward_sum(x_gauss))
        arena_all_ms = _median_ms(lambda: arena_f16.forward_all(x_gauss))
        speedup = loop_ms / arena_sum_ms
        assert speedup > 1.5, f"{label} expected clear speedup over Python loop, got {speedup:.2f}x"

        bench_results[label] = {
            "n_organs": n_organs,
            "batch_size": batch_size,
            "physical_bytes_fp16": arena_f16.physical_bytes(),
            "physical_bytes_fp32_scales": arena_f32.physical_bytes(),
            "float32_equivalent_bytes": arena_f16.float32_equivalent_bytes(),
            "compression_ratio_fp16": round(comp_f16, 4),
            "compression_ratio_fp32_scales": round(comp_f32, 4),
            "max_weight_diff_fp32": 0.0,
            "max_out_diff_fp32_all": diff_g_f32_all,
            "max_out_diff_fp32_sum_unif": diff_u_f32_sum,
            "max_out_diff_fp32_sum_gauss_abs": diff_g_f32_sum,
            "max_out_diff_fp32_sum_gauss_rel": rel_g_f32_sum,
            "fp32_arena_vs_true_f64_sum": arena_vs_true64,
            "fp32_pyloop_vs_true_f64_sum": pyloop_vs_true64,
            "max_out_diff_fp16_all_gauss": diff_g_f16_all,
            "max_out_diff_fp16_sum_n16_gauss": diff_n16_f16_sum,
            "max_out_diff_fp16_sum_n64_unif": diff_u_f16_sum,
            "max_out_diff_fp16_sum_n64_gauss_abs": diff_g_f16_sum,
            "max_out_diff_fp16_sum_n64_gauss_rel": rel_g_f16_sum,
            "python_loop_ms": round(loop_ms, 4),
            "arena_forward_sum_ms": round(arena_sum_ms, 4),
            "arena_forward_all_ms": round(arena_all_ms, 4),
            "speedup_vs_python_loop": round(speedup, 3),
        }

    return {
        "fail_closed_guards_passed": True,
        "odd_dims_max_diff_fp32": max(odd_diff_all, odd_diff_sum),
        "benchmarks": bench_results,
    }


def _serialize_organs_naive_float_json(organs: list[tuple[str, DissipativeInt4Organ]]) -> bytes:
    """Naive uncompressed JSON baseline storing float parameter lists."""
    payload = [
        {
            "organ_id": oid,
            "fc1_weight": org.fc1.weight.detach().cpu().tolist(),
            "fc1_bias": org.fc1.bias.detach().cpu().tolist(),
            "fc2_weight": org.fc2.weight.detach().cpu().tolist(),
            "fc2_bias": org.fc2.bias.detach().cpu().tolist(),
        }
        for oid, org in organs
    ]
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _serialize_arena_int4_json(arena: PackedOrganArena) -> bytes:
    """Even-stronger compact JSON baseline storing integer int4 codes + scales."""
    w1, b1, w2, b2 = arena.unpack_all_weights()
    s = arena.scales.detach().cpu().tolist()
    payload = []
    for idx, oid in enumerate(arena.organ_ids):
        sw1, sb1, sw2, sb2 = s[idx]
        q_w1 = [int(round(v / sw1)) if sw1 != 0 else 0 for v in w1[idx].reshape(-1).tolist()]
        q_b1 = [int(round(v / sb1)) if sb1 != 0 else 0 for v in b1[idx].reshape(-1).tolist()]
        q_w2 = [int(round(v / sw2)) if sw2 != 0 else 0 for v in w2[idx].reshape(-1).tolist()]
        q_b2 = [int(round(v / sb2)) if sb2 != 0 else 0 for v in b2[idx].reshape(-1).tolist()]
        payload.append({"id": oid, "s": s[idx], "w1": q_w1, "b1": q_b1, "w2": q_w2, "b2": q_b2})
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def _test_binary_persistence() -> dict:
    # Build N=64 arena including non-ASCII UTF-8 organ IDs to verify UTF-8 table round-trip
    raw_organs = _make_frozen_organs(64, 16, 32, 16, seed=31415)
    organs = [(f"organ::α_{i:02d}" if i % 8 == 0 else oid, org) for i, (oid, org) in enumerate(raw_organs)]
    arena = PackedOrganArena.from_organs(organs, scale_dtype=torch.float16)
    x = torch.randn(32, 16)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bin_path = tmp / "arena_v5.ocv5"
        written = arena.save_binary(bin_path)
        raw_bytes = bin_path.read_bytes()
        assert written == len(raw_bytes)
        assert raw_bytes[:8] == BINARY_MAGIC

        reloaded = PackedOrganArena.load_binary(bin_path)
        assert reloaded.organ_ids == arena.organ_ids
        assert reloaded.scale_dtype == arena.scale_dtype
        assert torch.equal(reloaded.packed_blob, arena.packed_blob)
        assert torch.equal(reloaded.scales, arena.scales)

        # Bit-exact 0.0 discrepancy on ALL unpacked weights AND outputs
        orig_w = arena.unpack_all_weights()
        rel_w = reloaded.unpack_all_weights()
        max_weight_reload_diff = max(
            float((a - b).abs().max().item()) for a, b in zip(orig_w, rel_w)
        )
        out_sum_diff = float((arena.forward_sum(x) - reloaded.forward_sum(x)).abs().max().item())
        out_all_diff = float((arena.forward_all(x) - reloaded.forward_all(x)).abs().max().item())
        assert max_weight_reload_diff == 0.0, max_weight_reload_diff
        assert out_sum_diff == 0.0 and out_all_diff == 0.0, (out_sum_diff, out_all_diff)

        # Verify unpack_organ reconstruction matches reloaded arena bit-for-bit
        o0 = reloaded.unpack_organ(0)
        o0_by_id = reloaded.unpack_organ(reloaded.organ_ids[0])
        assert torch.equal(o0.fc1.weight, o0_by_id.fc1.weight)
        assert float((o0(x) - reloaded.forward_all(x)[:, 0, :]).abs().max().item()) < 1e-6

        # Compare binary file size against naive float JSON, standard int4 JSON, and minified int4 JSON
        naive_json_bytes = _serialize_organs_naive_float_json(organs)
        int4_min_json_bytes = _serialize_arena_int4_json(arena)
        int4_std_json_bytes = json.dumps(json.loads(int4_min_json_bytes.decode("utf-8"))).encode("utf-8")
        ratio_vs_naive_json = len(naive_json_bytes) / len(raw_bytes)
        ratio_vs_int4_std_json = len(int4_std_json_bytes) / len(raw_bytes)
        ratio_vs_int4_min_json = len(int4_min_json_bytes) / len(raw_bytes)
        assert ratio_vs_naive_json > 5.0, f"Expected >5x smaller than naive JSON, got {ratio_vs_naive_json:.2f}x"
        assert ratio_vs_int4_std_json > 5.0, (
            f"Expected >5x smaller than standard int4 JSON, got {ratio_vs_int4_std_json:.2f}x"
        )
        assert ratio_vs_int4_min_json > 4.5, (
            f"Expected >4.5x smaller than minified int4 JSON, got {ratio_vs_int4_min_json:.2f}x"
        )

        # Empty (N=0) + odd-dim + float32-scale round-trips
        for tag, special in (
            ("empty", PackedOrganArena(8, 16, 8, scale_dtype=torch.float16)),
            ("odd_f32", PackedOrganArena.from_organs(_make_frozen_organs(5, 7, 13, 5, seed=9), scale_dtype=torch.float32)),
        ):
            sp_path = tmp / f"{tag}.ocv5"
            special.save_binary(sp_path)
            sp_rel = PackedOrganArena.load_binary(sp_path)
            assert sp_rel.organ_ids == special.organ_ids
            assert torch.equal(sp_rel.packed_blob, special.packed_blob)
            assert torch.equal(sp_rel.scales, special.scales)

        # Fail-closed corruption / tamper rejection checks
        corrupt_cases = {
            "bad_magic": b"BADMAGIC" + raw_bytes[8:],
            "bad_version": raw_bytes[:8] + struct.pack("<I", 99) + raw_bytes[12:],
            "bad_scale_bits": raw_bytes[:28] + struct.pack("<I", 64) + raw_bytes[32:],
            "truncated_header": raw_bytes[:10],
            "truncated_payload": raw_bytes[:-1],
            "trailing_garbage": raw_bytes + b"\x00",
        }
        rejected: list[str] = []
        for cname, bad_blob in corrupt_cases.items():
            cpath = tmp / f"corrupt_{cname}.ocv5"
            cpath.write_bytes(bad_blob)
            try:
                PackedOrganArena.load_binary(cpath)
            except ValueError:
                rejected.append(cname)
            else:
                raise AssertionError(f"Expected ValueError on corrupted binary case {cname}")
        assert len(rejected) == len(corrupt_cases)

    return {
        "binary_bytes": len(raw_bytes),
        "naive_float_json_bytes": len(naive_json_bytes),
        "standard_int4_json_bytes": len(int4_std_json_bytes),
        "minified_int4_json_bytes": len(int4_min_json_bytes),
        "binary_vs_naive_json_ratio": round(ratio_vs_naive_json, 3),
        "binary_vs_standard_int4_json_ratio": round(ratio_vs_int4_std_json, 3),
        "binary_vs_minified_int4_json_ratio": round(ratio_vs_int4_min_json, 3),
        "max_reload_weight_diff": max_weight_reload_diff,
        "max_reload_output_diff": max(out_sum_diff, out_all_diff),
        "corrupt_cases_rejected": rejected,
    }


def main() -> int:
    t0 = time.perf_counter()
    summary = {
        "track": "E1_packed_int4_arena",
        "torch_version": torch.__version__,
        "device": "cpu",
        "ast_and_hygiene": _test_ast_and_hygiene(),
        "tensor_bit_packing": _test_tensor_bit_packing(),
        "packed_organ_arena": _test_packed_organ_arena_and_speedup(),
        "binary_persistence": _test_binary_persistence(),
    }
    summary["total_wall_seconds"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
