import ast
import re
from pathlib import Path

import pytest
import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton import knobs
from triton._C.libtriton import ir, nvidia
from triton._common_ir import ENABLED
from triton.compiler.compiler import make_backend

pytestmark = pytest.mark.skipif(
    not ENABLED or not torch.cuda.is_available()
    or triton.runtime.driver.active.get_current_target().backend != "cuda",
    reason="requires the NVIDIA backend with CommonIR enabled",
)

TUTORIALS = Path(__file__).resolve().parents[2] / "python" / "tutorials"


def _load_kernel(tutorial, name):
    path = TUTORIALS / f"{tutorial}.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    [definition] = [node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == name]
    # Keep the original source and line numbers without running benchmarks.
    scope = {"__name__": tutorial, "__file__": str(path), "triton": triton,
             "tl": tl, "tle": tle}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def _context():
    context = ir.context()
    ir.load_dialects(context)
    make_backend(triton.runtime.driver.active.get_current_target()).load_dialects(context)
    return context


def _normalize_llir(text):
    return [line.strip() for line in text.splitlines()
            if line.strip() and not line.startswith((";", "source_filename ="))]


def _run_paths(monkeypatch, tmp_path, launch):
    monkeypatch.setattr(knobs.compilation, "disable_line_info", True)

    runs = {}
    for mode in ("warp", "baseline"):
        frontend = []

        def inspect_stages(backend, stages, compiler_options, language, capability):
            if mode == "baseline":
                del stages["warpir"]
            make_ttir = stages["ttir"]

            def capture_frontend(module, metadata):
                frontend.append(str(module))
                return make_ttir(module, metadata)

            stages["ttir"] = capture_frontend

        monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", inspect_stages)
        monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / f"{mode}-cache"))
        runs[mode] = launch()
        kernels, _ = runs[mode]
        assert len(frontend) == len(kernels)
        for (name, compiled), source in zip(kernels.items(), frontend):
            directory = tmp_path / name
            directory.mkdir(exist_ok=True)
            (directory / f"{mode}.frontend.ttir").write_text(source, encoding="utf-8")
            for stage in ("ttir", "warpir", "ttgir", "llir"):
                if stage in compiled.asm:
                    (directory / f"{mode}.{stage}").write_text(compiled.asm[stage], encoding="utf-8")
    return runs["warp"], runs["baseline"]


def _check_ir(tmp_path, candidate, baseline, *, pipelined_load=False):
    assert "warpir" not in baseline.asm
    context = _context()
    for stage in ("warpir", "ttgir"):
        stage_ir = candidate.asm[stage]
        assert "warp.store" in stage_ir
        if stage == "ttgir" and pipelined_load:
            # The original softmax has a single static load. Pipelining
            # consumes it and emits async copies and a shared-memory read.
            for op in ("ttg.async_copy_global_to_local", "ttg.local_load"):
                assert op in stage_ir and op in baseline.asm[stage]
            assert "warp.load" not in stage_ir
        else:
            assert "warp.load" in stage_ir
        source = tmp_path / f"warp.{stage}"
        parsed = ir.parse_mlir_module(str(source), context)
        assert parsed.verify()
        roundtrip = tmp_path / f"warp.roundtrip.{stage}"
        roundtrip.write_text(str(parsed), encoding="utf-8")
        assert ir.parse_mlir_module(str(roundtrip), context).verify()
    assert _normalize_llir(candidate.asm["llir"]) == _normalize_llir(baseline.asm["llir"])


@pytest.mark.parametrize("pipelined_load", [False, True], ids=["unaligned-fp16", "async-fp32"])
def test_fused_softmax(monkeypatch, tmp_path, pipelined_load):
    if pipelined_load and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("the async-copy case requires SM80 or later")
    kernel = _load_kernel("02-fused-softmax", "softmax_kernel")
    cols = 1024 if pipelined_load else 1023
    x = torch.arange(9 * cols, device="cuda", dtype=torch.float32).reshape(9, cols)
    x = x.remainder(29).mul_(0.125)
    if not pipelined_load:
        x = x.to(torch.float16)
    device = triton.runtime.driver.active.get_active_torch_device()
    properties = triton.runtime.driver.active.utils.get_device_properties(device.index)
    stages = 4 if properties["max_shared_mem"] > 200000 else 2

    def launch():
        kernel.device_caches.clear()
        y = torch.empty_like(x)
        # Use multiple rows per program so the persistent loop actually runs.
        compiled = kernel[(3,)](y, x, x.stride(0), y.stride(0), *x.shape,
                                BLOCK_SIZE=triton.next_power_of_2(x.shape[1]),
                                num_warps=8, num_stages=stages)
        assert compiled.metadata.num_warps == 8
        return {"softmax": compiled}, y

    (warp, actual), (baseline, reference) = _run_paths(monkeypatch, tmp_path, launch)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    warp_ir = warp["softmax"].asm["warpir"]
    assert "scf.for" in warp_ir and f"tt.num_stages = {stages} : i32" in warp_ir
    assert "tt.reduce" in warp_ir
    _check_ir(tmp_path / "softmax", warp["softmax"], baseline["softmax"],
              pipelined_load=pipelined_load)


@pytest.mark.parametrize("cols", [1024, 2048])
def test_layer_norm(monkeypatch, tmp_path, cols):
    tutorial = "05-layer-norm"
    forward = _load_kernel(tutorial, "_layer_norm_fwd_fused")
    backward_dx = _load_kernel(tutorial, "_layer_norm_bwd_dx_fused")
    backward_dwdb = _load_kernel(tutorial, "_layer_norm_bwd_dwdb")
    rows = 40
    x = torch.arange(rows * cols, device="cuda", dtype=torch.float32).reshape(rows, cols)
    x = x.remainder(29).mul_(0.125)
    w = x[0] + 1
    bias = x[1].clone()
    dy = x * 0.5 + 1
    block = triton.next_power_of_2(cols)
    warps = min(max(block // 256, 1), 8)
    group = 256 if cols <= 1024 else 128

    def launch():
        for kernel in (forward, backward_dx, backward_dwdb):
            kernel.device_caches.clear()
        y, dx = torch.empty_like(x), torch.empty_like(dy)
        mean, rstd = torch.empty_like(x[:, 0]), torch.empty_like(x[:, 0])
        locks = torch.zeros(2 * group, dtype=torch.int32, device=x.device)
        partial_dw = torch.zeros((group, cols), dtype=torch.float32, device=x.device)
        partial_db = torch.zeros_like(partial_dw)
        dw, db = torch.empty_like(w), torch.empty_like(bias)
        fwd = forward[(rows,)](x, y, w, bias, mean, rstd, x.stride(0), cols, 1e-5,
                              BLOCK_SIZE=block, num_warps=warps, num_ctas=1)
        bwd_dx = backward_dx[(rows,)](dx, dy, partial_dw, partial_db, x, w, mean, rstd, locks,
                                     x.stride(0), cols, GROUP_SIZE_M=group,
                                     BLOCK_SIZE_N=block, num_warps=warps)
        bwd_dwdb = backward_dwdb[(triton.cdiv(cols, 128),)](
            partial_dw, partial_db, dw, db, min(group, rows), cols,
            BLOCK_SIZE_M=32, BLOCK_SIZE_N=128, num_ctas=1,
        )
        assert fwd.metadata.num_warps == bwd_dx.metadata.num_warps == warps
        assert bwd_dwdb.metadata.num_warps == 4
        return {"forward": fwd, "backward-dx": bwd_dx, "backward-dwdb": bwd_dwdb}, (y, mean, rstd, dx, dw, db)

    (warp, actual), (baseline, reference) = _run_paths(monkeypatch, tmp_path, launch)
    for value, expected in zip(actual, reference):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    for name in ("forward", "backward-dwdb"):
        warp_ir = warp[name].asm["warpir"]
        assert re.search(r"scf\.for [^\n]*iter_args[^\n]*#warp_dist", warp_ir)
    dx_ir = warp["backward-dx"].asm["warpir"]
    for op in ("scf.if", "scf.while", "tt.atomic_cas", "tt.atomic_rmw", "gpu.barrier"):
        assert op in dx_ir
    for name in warp:
        _check_ir(tmp_path / name, warp[name], baseline[name])


@pytest.mark.parametrize("variant", ["pipeline", "reorder"])
def test_fused_inv_rope_fp8(monkeypatch, tmp_path, variant):
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("the original FP8 tutorial requires SM90 or later")
    kernel = _load_kernel("12-fused_inv_rope_fp8_quant_reorder",
                          f"_fused_inv_rope_fp8_quant_per_head_{variant}")
    tokens, padded_tokens, heads, head_dim = 3, 4, 4, 512
    x = torch.arange(tokens * heads * head_dim, device="cuda", dtype=torch.float32)
    x = x.remainder(31).mul_(0.0625).reshape(tokens, heads, head_dim).to(torch.float16)
    positions = torch.arange(tokens, device=x.device, dtype=torch.int64)
    phase = torch.arange(tokens * 32, device=x.device, dtype=torch.float32).reshape(tokens, 32) * 0.03125
    cache = torch.cat((phase.cos(), phase.sin()), dim=1)

    def launch():
        kernel.device_caches.clear()
        quantized = torch.empty((1, tokens, heads * head_dim), dtype=torch.float8_e4m3fn, device=x.device)
        # Use the tutorial's packed scales to exercise log2, ceil, and sum.
        scales = torch.empty((1, heads, padded_tokens), dtype=torch.int32, device=x.device).transpose(1, 2)
        compiled = kernel[(padded_tokens, 1)](
            x, positions, cache, quantized, scales, tokens, heads,
            x.stride(0), x.stride(1), cache.stride(0), quantized.stride(0),
            quantized.stride(1), scales.stride(0), scales.stride(2),
            fp8_max=torch.finfo(torch.float8_e4m3fn).max, eps=1e-10,
            QUANT_GROUP_SIZE=128, CHUNKS_PER_HEAD=4, ROPE_START=64,
            HALF_ROPE=32, TMA_ALIGNED_SCALES=True, HEADS_PER_PROGRAM=4,
        )
        assert compiled.metadata.num_warps == 4
        return {variant: compiled}, (quantized.view(torch.uint8), scales)

    (warp, actual), (baseline, reference) = _run_paths(monkeypatch, tmp_path, launch)
    for value, expected in zip(actual, reference):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    warp_ir = warp[variant].asm["warpir"]
    frontend = (tmp_path / variant / "warp.frontend.ttir").read_text(encoding="utf-8")
    assert "scf.for" in frontend and "tt.loop_unroll_factor" in frontend
    assert ("tt.reorder" if variant == "reorder" else "tt.num_stages") in frontend
    assert "tt.reshape" in warp_ir and "tt.reduce" in warp_ir
    _check_ir(tmp_path / variant, warp[variant], baseline[variant])


def test_scf_tensor_types_and_loop_attributes(tmp_path):
    path = tmp_path / "scf.ttir"
    path.write_text("""
module {
  tt.func public @scf_types(%ptr: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %pred: i1) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %four = arith.constant 4 : index
    %cst = arith.constant dense<0.000000e+00> : tensor<1024xf32>
    %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
    %base = tt.splat %ptr : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %ptrs = tt.addptr %base, %range : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %input = tt.load %ptrs : tensor<1024x!tt.ptr<f32>>
    %result:2 = scf.for %iv = %zero to %four step %one iter_args(%sum = %cst, %iter_ptrs = %ptrs)
        -> (tensor<1024xf32>, tensor<1024x!tt.ptr<f32>>) {
      %next = scf.if %pred -> (tensor<1024xf32>) {
        %loaded = tt.load %iter_ptrs : tensor<1024x!tt.ptr<f32>>
        %acc = arith.addf %sum, %loaded : tensor<1024xf32>
        %added = arith.addf %acc, %input : tensor<1024xf32>
        scf.yield %added : tensor<1024xf32>
      } else {
        scf.yield %sum : tensor<1024xf32>
      }
      scf.yield %next, %iter_ptrs : tensor<1024xf32>, tensor<1024x!tt.ptr<f32>>
    } {tt.num_stages = 2 : i32, tt.loop_unroll_factor = 4 : i32, tt.reorder = true, tle.reorder = true, tt.warp_specialize}
    %final = scf.while (%v = %result#0) : (tensor<1024xf32>) -> tensor<1024xf32> {
      scf.condition(%pred) %v : tensor<1024xf32>
    } do {
    ^bb0(%arg : tensor<1024xf32>):
      scf.yield %arg : tensor<1024xf32>
    }
    %out_ptrs = scf.if %pred -> (tensor<1024x!tt.ptr<f32>>) {
      scf.yield %result#1 : tensor<1024x!tt.ptr<f32>>
    } else {
      scf.yield %ptrs : tensor<1024x!tt.ptr<f32>>
    }
    tt.store %out_ptrs, %final : tensor<1024x!tt.ptr<f32>>
    tt.return
  }
}
""", encoding="utf-8")
    context = _context()
    module = ir.parse_mlir_module(str(path), context)
    pm = ir.pass_manager(context)
    target = triton.runtime.driver.active.get_current_target()
    nvidia.passes.warpir.add_to_warpir(pm, f"cuda:{target.arch}", 4, 32, 1)
    nvidia.passes.warpir.add_coalesce(pm, 4)
    pm.run(module, "check_scf_warpir")
    assert module.verify()
    text = str(module)
    assert "builtin.unrealized_conversion_cast" not in text
    for op in ("scf.for", "scf.if", "scf.while", "scf.yield", "scf.condition"):
        assert re.search(rf"{re.escape(op)}\b[^\n]*#warp_dist", text)
    assert all(attr in text for attr in ("tt.num_stages = 2 : i32", "tt.loop_unroll_factor = 4 : i32",
                                        "tt.reorder = true", "tle.reorder = true", "tt.warp_specialize"))
    outside_loop = text.split("scf.for", 1)[0]
    assert "warp.convert_layout" in outside_loop.split("warp.load", 1)[1]
