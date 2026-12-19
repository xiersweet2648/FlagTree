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
def _copy(src, dst, size, BLOCK: tl.constexpr, LOAD_VARIANT: tl.constexpr):
    offset = tl.arange(0, BLOCK)
    if LOAD_VARIANT == "unmasked":
        value = tl.load(src + offset)
    elif LOAD_VARIANT == "volatile":
        value = tl.load(src + offset, mask=offset < size, other=-7.0, volatile=True)
    elif LOAD_VARIANT == "cache":
        value = tl.load(src + offset, mask=offset < size, other=-7.0, cache_modifier=".cg")
    elif LOAD_VARIANT == "eviction":
        value = tl.load(src + offset, mask=offset < size, other=-7.0, eviction_policy="evict_last")
    else:
        value = tl.load(src + offset, mask=offset < size, other=-7.0)
    tl.store(dst + offset, value)


@triton.jit
def _copy_strided(src, dst, cols):
    row = tl.arange(0, 4)[:, None]
    col = tl.arange(0, 64)[None, :]
    value = tl.load(src + row * 71 + col, mask=col < cols, other=-7.0)
    tl.store(dst + row * 64 + col, value)


def _normalize_llir(text):
    return "\n".join(line.strip() for line in text.splitlines()
                     if line.strip() and not line.startswith((";", "source_filename =")))


def _check_both_paths(monkeypatch, tmp_path, kernel, src, expected, *args,
                      warp_op="load", initial=float("nan"), volatile_store=False, **options):
    monkeypatch.setattr(knobs.compilation, "disable_line_info", True)

    def configure_stages(backend, stages, compiler_options, language, capability, *, bypass=False):
        if bypass:
            del stages["warpir"]
        if volatile_store:
            make_ttir = stages["ttir"]

            def mark_volatile(module, metadata):
                module = make_ttir(module, metadata)
                # The Python store API does not expose volatile.
                ttir, count = re.subn(
                    r"(?m)^( *tt\.store [^:\n]+)( : )",
                    r'\1 {tt.is_volatile = true, tt.flagtree_hints = "warp-store-test"}\2',
                    str(module),
                )
                assert count == 1
                source = tmp_path / "volatile.ttir"
                source.write_text(ttir, encoding="utf-8")
                marked = ir.parse_mlir_module(str(source), module.context)
                marked.context = module.context
                return marked

            stages["ttir"] = mark_volatile

    monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", configure_stages)
    monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / "warp-cache"))
    kernel.device_caches.clear()
    out = torch.full_like(expected, initial)
    compiled = kernel[(1,)](src, out, *args, **options)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    warp_ir = compiled.asm["warpir"]
    for op in ("warp.load", "warp.store"):
        assert op in warp_ir
        assert op in compiled.asm["ttgir"]
    assert "#warp.distributed" in warp_ir
    assert "builtin.unrealized_conversion_cast" not in warp_ir
    assert re.search(r"tensor<[\dx]+f32, #warp_dist\w*>", warp_ir)
    if volatile_store:
        assert "isVolatile = true" in warp_ir
        assert "warp-store-test" in warp_ir
        assert "st.volatile.global" in compiled.asm["ptx"]
    path = tmp_path / f"{warp_op}.warpir"
    path.write_text(warp_ir, encoding="utf-8")
    context = ir.context()
    ir.load_dialects(context)
    make_backend(triton.runtime.driver.active.get_current_target()).load_dialects(context)
    parsed = ir.parse_mlir_module(str(path), context)
    assert parsed.verify()
    path.write_text(str(parsed), encoding="utf-8")
    assert ir.parse_mlir_module(str(path), context).verify()

    def bypass_warpir(*args):
        configure_stages(*args, bypass=True)

    monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", bypass_warpir)
    # Isolate both cache layers because the pipeline hook is not in the key.
    monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / "baseline-cache"))
    kernel.device_caches.clear()
    baseline_out = torch.full_like(expected, initial)
    baseline = kernel[(1,)](src, baseline_out, *args, **options)
    torch.testing.assert_close(baseline_out, expected, rtol=0, atol=0)
    torch.testing.assert_close(out, baseline_out, rtol=0, atol=0)
    assert "warpir" not in baseline.asm
    assert "warp.load" not in baseline.asm["ttgir"]
    assert "warp.store" not in baseline.asm["ttgir"]
    llvm_ir = _normalize_llir(compiled.asm["llir"])
    baseline_llvm_ir = _normalize_llir(baseline.asm["llir"])
    assert "warp.load" not in llvm_ir and "warp.store" not in llvm_ir
    assert 'asm ' in llvm_ir and "ld." in llvm_ir and "st." in llvm_ir
    assert llvm_ir == baseline_llvm_ir


@pytest.mark.parametrize("size,load_variant", [
    (32, "unmasked"),
    (19, "masked"),
    (19, "volatile"),
    (19, "cache"),
    (19, "eviction"),
])
def test_warpir_load(monkeypatch, tmp_path, size, load_variant):
    block = 32
    src = torch.arange(size, device="cuda", dtype=torch.float32) + 100
    expected = torch.full((block,), -7.0, device="cuda")
    expected[:size] = src
    _check_both_paths(monkeypatch, tmp_path, _copy, src, expected, size, BLOCK=block,
                      LOAD_VARIANT=load_variant, num_warps=1)


def test_warpir_load_strided(monkeypatch, tmp_path):
    src = torch.arange(4 * 71, device="cuda", dtype=torch.float32).reshape(4, 71)
    expected = torch.full((4, 64), -7.0, device="cuda")
    expected[:, :47] = src[:, :47]
    _check_both_paths(monkeypatch, tmp_path, _copy_strided, src, expected, 47, num_warps=1)


@triton.jit
def _store(src, dst, size, BLOCK: tl.constexpr, MODE: tl.constexpr):
    offset = tl.arange(0, BLOCK)
    value = tl.load(src + offset)
    if MODE == "unmasked":
        tl.store(dst + offset, value)
    elif MODE == "cache":
        tl.store(dst + offset, value, mask=offset < size, cache_modifier=".cg")
    elif MODE == "eviction":
        tl.store(dst + offset, value, mask=offset < size, eviction_policy="evict_last")
    else:
        tl.store(dst + offset, value, mask=offset < size)


@triton.jit
def _store_strided(src, dst, cols):
    row = tl.arange(0, 4)[:, None]
    col = tl.arange(0, 64)[None, :]
    value = tl.load(src + row * 64 + col)
    tl.store(dst + row * 71 + col, value, mask=col < cols)


@pytest.mark.parametrize("size,mode", [
    (32, "unmasked"),
    (19, "masked"),
    (19, "volatile"),
    (19, "cache"),
    (19, "eviction"),
])
def test_warpir_store(monkeypatch, tmp_path, size, mode):
    block = 32
    src = torch.arange(block, device="cuda", dtype=torch.float32) + 100
    expected = torch.full_like(src, -7.0)
    expected[:size] = src[:size]
    _check_both_paths(monkeypatch, tmp_path, _store, src, expected, size, warp_op="store",
                      initial=-7.0, volatile_store=mode == "volatile",
                      BLOCK=block, MODE=mode, num_warps=1)


def test_warpir_store_strided(monkeypatch, tmp_path):
    src = torch.arange(4 * 64, device="cuda", dtype=torch.float32).reshape(4, 64)
    expected = torch.full((4, 71), -7.0, device="cuda")
    expected[:, :47] = src[:, :47]
    _check_both_paths(monkeypatch, tmp_path, _store_strided, src, expected, 47,
                      warp_op="store", initial=-7.0, num_warps=1)


def test_multi_warp_uses_warpir(monkeypatch, tmp_path):
    src = torch.arange(512, device="cuda", dtype=torch.float32)
    _check_both_paths(monkeypatch, tmp_path, _copy, src, src, 512,
                      BLOCK=512, LOAD_VARIANT="unmasked", num_warps=4)


def test_multi_cta_uses_native_path():
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("multiple NVIDIA CTAs require SM90 or later")
    src = torch.arange(1024, device="cuda", dtype=torch.float32)
    out = torch.empty_like(src)
    compiled = _copy[(1,)](src, out, 1024, BLOCK=1024, LOAD_VARIANT="unmasked",
                          num_warps=4, num_ctas=2)
    assert "warpir" not in compiled.asm
    torch.testing.assert_close(out, src, rtol=0, atol=0)
