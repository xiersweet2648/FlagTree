import pytest
import torch
import triton
import triton.language as tl
from triton import knobs
from triton._C.libtriton import ir, passes
from triton._common_ir import ENABLED
from triton.compiler.compiler import make_backend


pytestmark = pytest.mark.skipif(
    not ENABLED or not torch.cuda.is_available()
    or triton.runtime.driver.active.get_current_target().backend != "cuda",
    reason="requires the NVIDIA backend with CommonIR enabled",
)

SIDE = 32


@triton.jit
def _layout_copy(src, dst):
    # Both paths replace this body with the explicit layout fixture.
    tl.store(dst, tl.load(src))


def _pointer_ir(label, arg):
    row_type = f"tensor<{SIDE}xi32, #{label}_row>"
    col_type = f"tensor<{SIDE}xi32, #{label}_col>"
    rows = f"tensor<{SIDE}x1xi32, #{label}>"
    cols = f"tensor<1x{SIDE}xi32, #{label}>"
    tile = f"tensor<{SIDE}x{SIDE}xi32, #{label}>"
    pointers = f"tensor<{SIDE}x{SIDE}x!tt.ptr<f32>, #{label}>"
    return f"""
    %{label}r = tt.make_range {{start = 0 : i32, end = {SIDE} : i32}} : {row_type}
    %{label}c = tt.make_range {{start = 0 : i32, end = {SIDE} : i32}} : {col_type}
    %{label}rx = tt.expand_dims %{label}r {{axis = 1 : i32}} : {row_type} -> {rows}
    %{label}cx = tt.expand_dims %{label}c {{axis = 0 : i32}} : {col_type} -> {cols}
    %{label}rb = tt.broadcast %{label}rx : {rows} -> {tile}
    %{label}cb = tt.broadcast %{label}cx : {cols} -> {tile}
    %{label}stride = arith.constant dense<{SIDE}> : {tile}
    %{label}rowoff = arith.muli %{label}rb, %{label}stride : {tile}
    %{label}offset = arith.addi %{label}rowoff, %{label}cb : {tile}
    %{label}base = tt.splat %{arg} : !tt.ptr<f32> -> {pointers}
    %{label}ptr = tt.addptr %{label}base, %{label}offset : {pointers}, {tile}
"""


def _module_ir(shared, op):
    # Moving one lane bit into registers is a shuffle. Exchanging the
    # contiguous axes places five lane bits in registers and requires scratch.
    dst_threads = "[32, 1]" if shared else "[2, 16]"
    dst_order = "[0, 1]" if shared else "[1, 0]"
    src_ty = f"tensor<{SIDE}x{SIDE}xf32, #a>"
    dst_ty = f"tensor<{SIDE}x{SIDE}xf32, #b>"
    return f"""#a = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [1, 32],
                    warpsPerCTA = [1, 1], order = [1, 0]}}>
#b = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = {dst_threads},
                    warpsPerCTA = [1, 1], order = {dst_order}}}>
#a_row = #ttg.slice<{{dim = 1, parent = #a}}>
#a_col = #ttg.slice<{{dim = 0, parent = #a}}>
#b_row = #ttg.slice<{{dim = 1, parent = #b}}>
#b_col = #ttg.slice<{{dim = 0, parent = #b}}>
module attributes {{"ttg.num-warps" = 1 : i32, "ttg.num-ctas" = 1 : i32,
                   "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @_layout_copy(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {{
    {_pointer_ir("a", "src")}
    %value = tt.load %aptr : tensor<{SIDE}x{SIDE}x!tt.ptr<f32>, #a>
    %converted = {op} %value : {src_ty} -> {dst_ty}
    {_pointer_ir("b", "dst")}
    tt.store %bptr, %converted : tensor<{SIDE}x{SIDE}x!tt.ptr<f32>, #b>
    tt.return
  }}
}}
"""


def _normalize_llir(text):
    return "\n".join(line.strip() for line in text.splitlines()
                     if line.strip() and not line.startswith((";", "source_filename =")))


@pytest.mark.parametrize("shared", [False, True], ids=["warp-shuffle", "shared-memory"])
def test_warpir_convert_layout(monkeypatch, tmp_path, shared):
    monkeypatch.setattr(knobs.compilation, "disable_line_info", True)
    source = torch.arange(SIDE * SIDE, device="cuda", dtype=torch.float32)
    compiled_ir = {}
    for enabled in (True, False):
        name = "warp" if enabled else "baseline"
        fixture = tmp_path / f"{name}.mlir"
        op = "warp.convert_layout" if enabled else "ttg.convert_layout"
        fixture.write_text(_module_ir(shared, op), encoding="utf-8")

        def configure(backend, stages, options, language, capability):
            def parse(module, metadata):
                parsed = ir.parse_mlir_module(str(fixture), module.context)
                parsed.context = module.context
                return parsed

            def convert_boundary(module, metadata):
                pm = ir.pass_manager(module.context)
                passes.ttir.add_convert_to_ttgpuir(pm, f"cuda:{capability}", 1, 32, 1)
                pm.run(module, "warp-layout-boundary")
                return module

            # Run the actual conversion boundary on prescribed layouts.
            # Keep downstream optimizations from picking different layouts for
            # the fixture before the branch under test reaches make_llir.
            if enabled:
                stages["warpir"] = parse
            else:
                del stages["warpir"]
                stages["ttir"] = parse
            stages["ttgir"] = convert_boundary

        monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", configure)
        monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / f"{name}-cache"))
        _layout_copy.device_caches.clear()
        output = torch.empty_like(source)
        compiled = _layout_copy[(1,)](source, output, num_warps=1, num_ctas=1)
        torch.testing.assert_close(output, source, rtol=0, atol=0)
        compiled_ir[name] = compiled.asm

    candidate, baseline = compiled_ir["warp"], compiled_ir["baseline"]
    assert candidate["warpir"].count("warp.convert_layout ") == 1
    assert "warpir" not in baseline
    assert baseline["ttgir"].count("ttg.convert_layout ") == 1
    assert candidate["ttgir"].count("warp.convert_layout ") == (0 if shared else 1)
    assert candidate["ttgir"].count("ttg.convert_layout ") == (1 if shared else 0)

    path = tmp_path / "roundtrip.ttgir"
    path.write_text(candidate["ttgir"], encoding="utf-8")
    ctx = ir.context()
    ir.load_dialects(ctx)
    make_backend(triton.runtime.driver.active.get_current_target()).load_dialects(ctx)
    parsed = ir.parse_mlir_module(str(path), ctx)
    assert parsed.verify()
    path.write_text(str(parsed), encoding="utf-8")
    assert ir.parse_mlir_module(str(path), ctx).verify()

    llir = candidate["llir"]
    assert ("@global_smem" in llir) == shared
    if not shared:
        assert "shfl.sync" in llir
    assert _normalize_llir(llir) == _normalize_llir(baseline["llir"])
