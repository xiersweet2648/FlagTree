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
def _transpose(src, dst, ROWS: tl.constexpr, COLS: tl.constexpr):
    row = tl.arange(0, ROWS)
    col = tl.arange(0, COLS)
    values = tl.load(src + row[:, None] * COLS + col[None, :])
    transposed = tl.trans(values)
    tl.store(dst + col[:, None] * ROWS + row[None, :], transposed)


@triton.jit
def _reduce_broadcast(src, dst, ROWS: tl.constexpr, COLS: tl.constexpr):
    row = tl.arange(0, ROWS)[:, None]
    col = tl.arange(0, COLS)[None, :]
    values = tl.load(src + row * COLS + col)
    centered = values - tl.sum(values, axis=1)[:, None]
    tl.store(dst + row + col * ROWS, centered)


@triton.jit
def _strided_copy(src, dst, ROWS: tl.constexpr, COLS: tl.constexpr):
    row = tl.arange(0, ROWS)[:, None]
    col = tl.arange(0, COLS)[None, :]
    values = tl.load(src + row * (COLS + 4) + col)
    tl.store(dst + row + col * (ROWS + 4), values)


def _normalize_llir(text):
    return "\n".join(line.strip() for line in text.splitlines()
                     if line.strip() and not line.startswith((";", "source_filename =")))


@pytest.mark.parametrize("case", ["transpose", "reduce_broadcast", "strided_copy"])
def test_warpir_convert_layout(monkeypatch, tmp_path, case):
    rows, cols = 16, 32
    values = (torch.arange(rows * cols, device="cuda", dtype=torch.float32) % 11).reshape(rows, cols)
    if case == "transpose":
        kernel = _transpose
        source = values
        expected = values.T.contiguous()
    elif case == "reduce_broadcast":
        kernel = _reduce_broadcast
        source = values
        expected = (values - values.sum(dim=1, keepdim=True)).T.contiguous()
    else:
        kernel = _strided_copy
        source = torch.zeros((rows, cols + 4), device="cuda")
        source[:, :cols] = values
        expected = torch.full((cols, rows + 4), -1.0, device="cuda")
        expected[:, :rows] = values.T

    monkeypatch.setattr(knobs.compilation, "disable_line_info", True)
    monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", None)
    monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / "warp-cache"))
    kernel.device_caches.clear()
    actual = torch.full_like(expected, -1.0)
    compiled = kernel[(1,)](source, actual, ROWS=rows, COLS=cols, num_warps=1, num_ctas=1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    ttgir = compiled.asm["ttgir"]
    assert "warp.convert_layout " in ttgir
    assert "ttg.convert_layout " not in ttgir
    path = tmp_path / "layout.ttgir"
    path.write_text(ttgir, encoding="utf-8")
    context = ir.context()
    ir.load_dialects(context)
    make_backend(triton.runtime.driver.active.get_current_target()).load_dialects(context)
    parsed = ir.parse_mlir_module(str(path), context)
    assert parsed.verify()
    path.write_text(str(parsed), encoding="utf-8")
    assert ir.parse_mlir_module(str(path), context).verify()

    def bypass_warpir(backend, stages, options, language, capability):
        del stages["warpir"]

    monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", bypass_warpir)
    monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / "baseline-cache"))
    kernel.device_caches.clear()
    baseline_out = torch.full_like(expected, -1.0)
    baseline = kernel[(1,)](source, baseline_out, ROWS=rows, COLS=cols, num_warps=1, num_ctas=1)
    torch.testing.assert_close(baseline_out, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, baseline_out, rtol=0, atol=0)
    assert "warpir" not in baseline.asm
    assert "ttg.convert_layout " in baseline.asm["ttgir"]
    assert _normalize_llir(compiled.asm["llir"]) == _normalize_llir(baseline.asm["llir"])
