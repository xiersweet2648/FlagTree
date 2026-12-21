import re

import pytest
import torch
import triton
import triton.language as tl
from triton import knobs
from triton._C.libtriton import ir
from triton._common_ir import ENABLED
from triton.compiler.compiler import make_backend

pytestmark = pytest.mark.skipif(
    not ENABLED or not torch.cuda.is_available()
    or triton.runtime.driver.active.get_current_target().backend != "cuda",
    reason="requires the NVIDIA backend with CommonIR enabled",
)


@triton.jit
def _copy_2d(src, dst, COL_MAJOR_LOAD: tl.constexpr):
    row = tl.arange(0, 32)[:, None]
    col = tl.arange(0, 32)[None, :]
    col_major = row + col * 32
    if COL_MAJOR_LOAD:
        src_offset = col_major
    else:
        src_offset = row * 32 + col
    value = tl.load(src + src_offset)
    tl.store(dst + col_major, value)


@triton.jit
def _copy_with_different_alignment(src, dst):
    offset = tl.arange(0, 128)
    # f32 pointers are 8-byte aligned at src + 2 and 4-byte aligned at dst + 1.
    # Changing 2 elements per thread to 1 exchanges a single register/lane bit.
    value = tl.load(src + (offset + 2))
    tl.store(dst + (offset + 1), value)


@triton.jit
def _copy_within_four_warps(src, dst):
    warp_tile = tl.arange(0, 4)[None, None, :] * 64
    row = tl.arange(0, 8)[:, None, None]
    col = tl.arange(0, 8)[None, :, None]
    value = tl.load(src + (warp_tile + row * 8 + col + 2))
    tl.store(dst + (warp_tile + row + col * 8 + 2), value)


@triton.jit
def _sum_tiles_with_loop_pointer(src, dst, cols, steps):
    rows = tl.arange(0, 32)[:, None]
    lanes = tl.arange(0, 32)[None, :]
    columns = (tl.program_id(0) * 32 + lanes) % cols
    ptrs = src + rows * 64 + columns
    total = tl.full((32, 32), 0, tl.float32)
    for _ in range(steps):
        total += tl.load(ptrs).to(tl.float32)
        ptrs += 32 * 64
    tl.store(dst + rows * 32 + lanes, total)


def _normalize_llir(text):
    return [line.strip() for line in text.splitlines()
            if line.strip() and not line.startswith((";", "source_filename ="))]


def _verify_round_trip(path, context):
    module = ir.parse_mlir_module(str(path), context)
    assert module.verify()
    roundtrip = path.with_suffix(".roundtrip" + path.suffix)
    roundtrip.write_text(str(module), encoding="utf-8")
    assert ir.parse_mlir_module(str(roundtrip), context).verify()


@pytest.mark.parametrize("case", ["column", "shuffle", "shared", "cross-warp",
                                  "multi-warp-shuffle"])
def test_warpir_coalesce(monkeypatch, tmp_path, case):
    device = "cuda"
    if case == "shuffle":
        kernel = _copy_with_different_alignment
        src = torch.arange(130, device=device, dtype=torch.float32)
        expected = torch.full_like(src, -1)
        expected[1:129] = src[2:]
        kwargs = {}
    elif case == "multi-warp-shuffle":
        kernel = _copy_within_four_warps
        src = torch.arange(258, device=device, dtype=torch.float32)
        expected = torch.full_like(src, -1)
        expected[2:] = src[2:].reshape(4, 8, 8).transpose(1, 2).contiguous().flatten()
        kwargs = {}
    else:
        kernel = _copy_2d
        src = torch.arange(32 * 32, device=device, dtype=torch.float32)
        expected = src if case == "column" else src.reshape(32, 32).T.contiguous().flatten()
        kwargs = {"COL_MAJOR_LOAD": case == "column"}

    def bypass_warpir(backend, stages, options, language, capability):
        del stages["warpir"]

    monkeypatch.setattr(knobs.compilation, "disable_line_info", True)
    results = {}
    for mode in ("warp", "baseline"):
        if mode == "baseline":
            monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", bypass_warpir)
        monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / f"{mode}-cache"))
        kernel.device_caches.clear()
        out = torch.full_like(expected, -1)
        num_warps = 4 if case in ("cross-warp", "multi-warp-shuffle") else 1
        compiled = kernel[(1,)](src, out, num_warps=num_warps, num_ctas=1, **kwargs)
        results[mode] = (compiled.asm, out)
        for stage in ("ttir", "warpir", "ttgir", "llir"):
            if stage in compiled.asm:
                (tmp_path / f"{mode}.{stage}").write_text(compiled.asm[stage], encoding="utf-8")

    (candidate, actual), (baseline, reference) = results["warp"], results["baseline"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(reference, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert "warpir" not in baseline
    assert "builtin.unrealized_conversion_cast" not in candidate["warpir"]
    assert "warp.convert_layout " in candidate["warpir"]

    context = ir.context()
    ir.load_dialects(context)
    make_backend(triton.runtime.driver.active.get_current_target()).load_dialects(context)
    for stage in ("warpir", "ttgir"):
        _verify_round_trip(tmp_path / f"warp.{stage}", context)

    if case == "column":
        col_layouts = re.findall(
            r"(?m)^(#\w+) = #warp\.distributed<.*elements_per_thread = \[4, 1\], order = \[0, 1\]",
            candidate["warpir"],
        )
        assert col_layouts
        for opname in ("warp.load", "warp.store"):
            [operation] = [line for line in candidate["warpir"].splitlines() if opname in line]
            assert any(f", {layout}>" in operation for layout in col_layouts)
        assert "convert_layout " not in candidate["ttgir"]
    elif case in ("shuffle", "multi-warp-shuffle"):
        assert candidate["ttgir"].count("warp.convert_layout ") == 1
        assert "ttg.convert_layout " not in candidate["ttgir"]
        assert "@global_smem" not in candidate["llir"]
        assert "shfl.sync" in candidate["llir"]
        if case == "multi-warp-shuffle":
            assert "warpsPerCTA = [1, 1, 4]" in candidate["ttgir"]
    else:
        assert candidate["ttgir"].count("ttg.convert_layout ") == 1
        assert "warp.convert_layout " not in candidate["ttgir"]
        assert "@global_smem" in candidate["llir"]
        if case == "cross-warp":
            assert "warpsPerCTA = [4, 1]" in candidate["ttgir"]
            assert "warpsPerCTA = [1, 4]" in candidate["ttgir"]

    assert _normalize_llir(candidate["llir"]) == _normalize_llir(baseline["llir"])


def test_warpir_coalesce_loop_pointer(monkeypatch, tmp_path):
    monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / "cache"))
    _sum_tiles_with_loop_pointer.device_caches.clear()
    src = torch.arange(3 * 32 * 64, device="cuda", dtype=torch.float16)
    src = src.reshape(3, 32, 64)
    out = torch.empty((32, 32), device="cuda", dtype=torch.float32)
    compiled = _sum_tiles_with_loop_pointer[(1,)](src, out, 64, 3, num_warps=4, num_ctas=1)
    torch.testing.assert_close(out, src[:, :, :32].float().sum(dim=0), rtol=0, atol=0)

    warp_ir = compiled.asm["warpir"]
    assert "arith.remsi" in warp_ir
    assert re.search(r"scf\.for [^\n]*iter_args[^\n]*tensor<32x32x!tt\.ptr<f16>, #", warp_ir)
    [load] = [line for line in warp_ir.splitlines() if '"warp.load"' in line]
    layouts = re.findall(
        r"(?m)^(#\w+) = #warp\.distributed<.*elements_per_thread = \[1, 8\], order = \[1, 0\]",
        warp_ir,
    )
    assert any(f", {layout}>" in load for layout in layouts), warp_ir
