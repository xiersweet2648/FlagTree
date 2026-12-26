import re

import torch
import triton

from test_warpir_coalesce import _copy_2d
from triton._C.libtriton import ir, nvidia

from test_warpir_tutorials_batch2 import _context, _load_kernel, _run_paths, pytestmark as pytestmark
from test_warpir_tutorials_batch3 import _run_matmul_paths


def _compare(monkeypatch, tmp_path, launch):
    candidate, baseline = _run_paths(monkeypatch, tmp_path, launch)
    (warp, actual), (native, reference) = candidate, baseline
    assert "warpir" not in native["kernel"].asm
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    return warp["kernel"].asm, native["kernel"].asm


def test_vector_add_rematerializes_entire_chain(monkeypatch, tmp_path):
    kernel = _load_kernel("01-vector-add", "add_kernel")
    x = torch.arange(1123, device="cuda", dtype=torch.float32)
    y = x * -2 + 3

    def launch():
        kernel.device_caches.clear()
        out = torch.empty_like(x)
        compiled = kernel[(2,)](x, y, out, x.numel(), BLOCK_SIZE=1024, num_warps=4)
        torch.testing.assert_close(out, x + y, rtol=0, atol=0)
        return {"kernel": compiled}, out

    warp, baseline = _compare(monkeypatch, tmp_path, launch)
    assert "warp.convert_layout" not in warp["warpir"]
    assert "warp.load" in warp["warpir"] and "warp.store" in warp["warpir"]
    assert warp["llir"] == baseline["llir"]


def test_softmax_keeps_one_exp(monkeypatch, tmp_path):
    kernel = _load_kernel("02-fused-softmax", "softmax_kernel")
    rows, cols = 9, 1024
    x = torch.arange(rows * cols, device="cuda", dtype=torch.float32).reshape(rows, cols)
    x = x.remainder(29).mul_(0.125)
    driver = triton.runtime.driver.active
    properties = driver.utils.get_device_properties(x.device.index)
    stages = 4 if properties["max_shared_mem"] > 200000 else 2

    def launch():
        kernel.device_caches.clear()
        out = torch.empty_like(x)
        compiled = kernel[(3,)](out, x, x.stride(0), out.stride(0), rows, cols,
                                BLOCK_SIZE=cols, num_warps=8, num_stages=stages)
        return {"kernel": compiled}, out

    warp, baseline = _compare(monkeypatch, tmp_path, launch)
    warp_ir = warp["warpir"]
    assert warp_ir.count("math.exp") == 1
    for line in warp_ir.splitlines():
        if "warp.convert_layout" in line:
            assert "!tt.ptr" not in line and "xi1," not in line
            assert not re.search(r"warp.convert_layout %cst\b", line)
    assert warp["llir"] == baseline["llir"]


def test_matmul_promotes_loop_pointer_layouts(monkeypatch, tmp_path):
    warp, baseline = _run_matmul_paths(monkeypatch, tmp_path)
    warp_ir = warp["warpir"]
    layouts = set(re.findall(
        r"(?m)^(#\w+) = #warp\.distributed<.*elements_per_thread = \[1, 8\], order = \[1, 0\]", warp_ir))
    [loop] = [line for line in warp_ir.splitlines() if "scf.for " in line]
    assert "%a_ptrs =" in loop and "%b_ptrs =" in loop
    [a_layout, b_layout] = re.findall(r"tensor<\d+x\d+x!tt\.ptr<f16>, (#\w+)>", loop)
    assert a_layout in layouts and b_layout in layouts and a_layout != b_layout
    assert not re.search(r"warp.convert_layout %(?:a_ptrs|b_ptrs|cst[_0-9]*)\b", warp_ir)
    assert "ttng.warp_group_dot" in warp["ttgir"] and "ttg.local_load" not in warp["ttgir"]
    for stage in ("llir", "ptx", "cubin"):
        assert warp[stage] == baseline[stage]


def test_transpose_keeps_required_conversion(monkeypatch, tmp_path):
    x = torch.arange(32 * 32, device="cuda", dtype=torch.float32)
    expected = x.reshape(32, 32).T.contiguous().flatten()

    def launch():
        _copy_2d.device_caches.clear()
        out = torch.empty_like(x)
        compiled = _copy_2d[(1,)](x, out, COL_MAJOR_LOAD=False, num_warps=1)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        return {"kernel": compiled}, out

    warp, baseline = _compare(monkeypatch, tmp_path, launch)
    warp_ir = warp["warpir"]
    layouts = dict(re.findall(
        r"(?m)^(#\w+) = #warp\.distributed<.*elements_per_thread = \[(1, 4|4, 1)\]", warp_ir))
    conversions = re.findall(r"warp.convert_layout .*?, (#\w+)> -> tensor<.*?, (#\w+)>", warp_ir)
    assert any(layouts.get(src) == "1, 4" and layouts.get(dst) == "4, 1" for src, dst in conversions)
    assert warp["llir"] == baseline["llir"]


def test_exp_with_different_layout_users_is_not_cloned(tmp_path):
    path = tmp_path / "shared_exp.warpir"
    path.write_text("""\
#base = #warp.distributed<{warp_size = 32, threadsPerWarp = [32], elements_per_thread = [1], order = [0]}>
#wide = #warp.distributed<{warp_size = 32, threadsPerWarp = [32], elements_per_thread = [4], order = [0]}>
module {
  tt.func public @shared_exp(%p: !tt.ptr<f32>, %scalar: f32) {
    %x = tt.splat %scalar : f32 -> tensor<128xf32, #base>
    %v = math.exp %x : tensor<128xf32, #base>
    %w = warp.convert_layout %v : tensor<128xf32, #base> -> tensor<128xf32, #wide>
    %p0 = tt.splat %p : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #base>
    %p1 = tt.splat %p : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>, #wide>
    warp.store %v -> %p0 : tensor<128xf32, #base>, tensor<128x!tt.ptr<f32>, #base>
    warp.store %w -> %p1 : tensor<128xf32, #wide>, tensor<128x!tt.ptr<f32>, #wide>
    tt.return
  }
}
""", encoding="utf-8")
    context = _context()
    module = ir.parse_mlir_module(str(path), context)
    pm = ir.pass_manager(context)
    nvidia.passes.warpir.add_remove_layout_conversions(pm)
    pm.run(module, "check_shared_exp")
    assert module.verify()
    text = str(module)
    assert text.count("math.exp") == 1
    assert text.count("warp.convert_layout") == 1
