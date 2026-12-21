import ast
import re

import pytest
import torch
import triton
import triton.language as tl

from test_warpir_tutorials_batch2 import TUTORIALS, _run_paths, pytestmark as pytestmark


def _load_matmul_kernel():
    path = TUTORIALS / "03-matrix-multiplication.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    [definition] = [node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == "matmul_kernel"]
    # Keep the original JIT kernel and select one CUDA tuning config explicitly.
    definition.decorator_list = definition.decorator_list[-1:]
    scope = {"__name__": "tutorial_matmul", "__file__": str(path), "triton": triton, "tl": tl}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), scope)
    return scope["matmul_kernel"]


def _run_matmul_paths(monkeypatch, tmp_path):
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("compares the NVIDIA SM90 WGMMA pipeline")
    kernel = _load_matmul_kernel()
    m, n, k = 128, 256, 128
    a = torch.arange(m * k, device="cuda", dtype=torch.int32).reshape(m, k).remainder(17).sub(8).half() * 0.125
    b = torch.arange(k * n, device="cuda", dtype=torch.int32).reshape(k, n).remainder(13).sub(6).half() * 0.125
    expected = a @ b

    def launch():
        kernel.device_caches.clear()
        out = torch.empty((m, n), dtype=torch.float16, device=a.device)
        compiled = kernel[(4,)](a, b, out, m, n, k, *a.stride(), *b.stride(), *out.stride(),
                                BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=32,
                                GROUP_SIZE_M=8, ACTIVATION="", num_warps=4, num_stages=4, num_ctas=1)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        return {"kernel": compiled}, out

    (warp, actual), (native, reference) = _run_paths(monkeypatch, tmp_path, launch)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert "warpir" not in native["kernel"].asm
    return warp["kernel"].asm, native["kernel"].asm


def test_matmul_uses_shared_memory_for_both_wgmma_operands(monkeypatch, tmp_path):
    warp, baseline = _run_matmul_paths(monkeypatch, tmp_path)
    assert warp["warpir"].count('"warp.load"') == 2
    assert "warp.store" in warp["warpir"]
    for ttgir in (warp["ttgir"], baseline["ttgir"]):
        [wgmma] = [line for line in ttgir.splitlines() if "ttng.warp_group_dot " in line]
        shared = set(re.findall(r"(?m)^(#\w+) = #ttg\.nvmma_shared<", ttgir))
        operands = re.findall(r"!ttg\.memdesc<\d+x\d+xf16, (#\w+), #smem", wgmma)
        assert len(operands) == 2 and set(operands) <= shared
        assert "ttg.local_load" not in ttgir and "ttg.dot_op" not in ttgir
    assert warp["llir"] == baseline["llir"]
