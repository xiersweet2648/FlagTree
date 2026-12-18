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
def _vector(lhs, rhs, dst, size, ADD: tl.constexpr):
    offset = tl.arange(0, 32)
    mask = offset < size
    value = tl.load(lhs + offset, mask, other=-7.0)
    if ADD:
        value += tl.load(rhs + offset, mask, other=3.0)
    tl.store(dst + offset, value)


@triton.jit
def _strided(src, dst, cols, REDUCE: tl.constexpr):
    row = tl.arange(0, 4)[:, None]
    col = tl.arange(0, 64)[None, :]
    value = tl.load(src + (row * 71 + col), col < cols, other=-7.0)
    if REDUCE:
        value = tl.abs(value - tl.sum(value, axis=1)[:, None])
    tl.store(dst + (row * 64 + col), value)


def _normalize_llir(text):
    return [line.strip() for line in text.splitlines()
            if line.strip() and not line.startswith((";", "source_filename ="))]


def _verify_round_trip(text, path, context):
    path.write_text(text, encoding="utf-8")
    module = ir.parse_mlir_module(str(path), context)
    assert module.verify()
    round_trip = path.with_suffix(".roundtrip" + path.suffix)
    round_trip.write_text(str(module), encoding="utf-8")
    assert ir.parse_mlir_module(str(round_trip), context).verify()


def _check_simt_chain(monkeypatch, tmp_path, launch, expected, warp_ops, *, mixed=False):
    monkeypatch.setattr(knobs.compilation, "disable_line_info", True)
    monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / "warp-cache"))
    out = torch.full_like(expected, float("nan"))
    compiled = launch(out)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)

    warp_ir = compiled.asm["warpir"]
    ttgir = compiled.asm["ttgir"]
    assert "builtin.unrealized_conversion_cast" not in ttgir
    for op in ("warp.load", "warp.store", *warp_ops):
        assert op in warp_ir
        assert op in ttgir
    assert "#warp.distributed" in warp_ir
    if mixed:
        assert "tt.reduce" in warp_ir
        assert "builtin.unrealized_conversion_cast" in warp_ir
    else:
        assert "builtin.unrealized_conversion_cast" not in warp_ir

    context = ir.context()
    ir.load_dialects(context)
    make_backend(triton.runtime.driver.active.get_current_target()).load_dialects(context)
    for stage in ("warpir", "ttgir"):
        _verify_round_trip(compiled.asm[stage], tmp_path / f"warp.{stage}", context)
    (tmp_path / "warp.ttir").write_text(compiled.asm["ttir"], encoding="utf-8")

    def bypass_warpir(backend, stages, options, language, capability):
        del stages["warpir"]

    monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", bypass_warpir)
    monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / "baseline-cache"))
    baseline_out = torch.full_like(expected, float("nan"))
    baseline = launch(baseline_out)
    assert "warpir" not in baseline.asm
    torch.testing.assert_close(baseline_out, expected, rtol=0, atol=0)
    torch.testing.assert_close(out, baseline_out, rtol=0, atol=0)

    llvm_ir = _normalize_llir(compiled.asm["llir"])
    baseline_llvm_ir = _normalize_llir(baseline.asm["llir"])
    (tmp_path / "warp.llir").write_text("\n".join(llvm_ir), encoding="utf-8")
    (tmp_path / "baseline.llir").write_text("\n".join(baseline_llvm_ir), encoding="utf-8")
    (tmp_path / "baseline.ttgir").write_text(baseline.asm["ttgir"], encoding="utf-8")
    (tmp_path / "baseline.ttir").write_text(baseline.asm["ttir"], encoding="utf-8")
    assert llvm_ir == baseline_llvm_ir
    return warp_ir


@pytest.mark.parametrize("add", [False, True], ids=["copy", "add"])
def test_vector_simt_chain(monkeypatch, tmp_path, add):
    lhs = torch.arange(19, device="cuda", dtype=torch.float32)
    rhs = lhs * 2 + 100
    expected = torch.full((32,), -4.0 if add else -7.0, device="cuda")
    expected[:19] = lhs + rhs if add else lhs

    def launch(out):
        _vector.device_caches.clear()
        return _vector[(1,)](lhs, rhs, out, 19, ADD=add, num_warps=1, num_ctas=1)

    warp_ir = _check_simt_chain(monkeypatch, tmp_path, launch, expected, ())
    assert "tt.make_range" in warp_ir and "tt.splat" in warp_ir and "tt.addptr" in warp_ir
    assert "arith.cmpi" in warp_ir and "arith.constant dense<" in warp_ir
    if add:
        assert "arith.addf" in warp_ir


@pytest.mark.parametrize("reduce", [False, True], ids=["pure", "reduce_boundary"])
def test_strided_simt_chain(monkeypatch, tmp_path, reduce):
    src = torch.arange(4 * 71, device="cuda", dtype=torch.float32).reshape(4, 71)
    expected = torch.full((4, 64), -7.0, device="cuda")
    expected[:, :47] = src[:, :47]
    if reduce:
        expected = torch.abs(expected - expected.sum(dim=1, keepdim=True))

    def launch(out):
        _strided.device_caches.clear()
        return _strided[(1,)](src, out, 47, REDUCE=reduce, num_warps=1, num_ctas=1)

    warp_ir = _check_simt_chain(monkeypatch, tmp_path, launch, expected,
                               ("warp.expand_dims", "warp.broadcast"), mixed=reduce)
    assert "arith.muli" in warp_ir and "arith.addi" in warp_ir
    if reduce:
        assert "math.absf" in warp_ir
