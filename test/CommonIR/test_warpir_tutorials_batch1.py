import ast
from pathlib import Path

import pytest
import torch
import triton
import triton.language as tl
from triton import knobs
from triton._C.libtriton import ir
from triton._common_ir import ENABLED
from triton.compiler.compiler import make_backend
from triton.language.extra import libdevice

pytestmark = pytest.mark.skipif(
    not ENABLED or not torch.cuda.is_available()
    or triton.runtime.driver.active.get_current_target().backend != "cuda",
    reason="requires the NVIDIA backend with CommonIR enabled",
)

TUTORIALS = Path(__file__).resolve().parents[2] / "python" / "tutorials"
BLOCK = 1024


def _load_kernel(tutorial, name):
    path = TUTORIALS / f"{tutorial}.py"
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    [definition] = [node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == name]
    # Execute the original decorated function without running the tutorial's
    # top-level demonstration or benchmarks. Keep the source file and lines.
    scope = {"__name__": tutorial, "__file__": str(path), "triton": triton,
             "tl": tl, "libdevice": libdevice}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def _seeded_keep(size, seed, p, device):
    # Scalar Philox4x32-10 reference for the tutorial's nonnegative offsets.
    mask = (1 << 32) - 1
    integers = []
    for offset in range(size):
        a, b, c, d = offset, 0, 0, 0
        key_a, key_b = seed & mask, seed >> 32
        for _ in range(10):
            low = a * 0xD2511F53
            high = c * 0xCD9E8D57
            a, b, c, d = (high >> 32) ^ b ^ key_a, high & mask, (low >> 32) ^ d ^ key_b, low & mask
            key_a = (key_a + 0x9E3779B9) & mask
            key_b = (key_b + 0xBB67AE85) & mask
        integers.append(mask - a if a >> 31 else a)
    return torch.tensor(integers, dtype=torch.float32, device=device) * 4.6566127342e-10 > p


def _case_inputs(case):
    size = 1123
    x = torch.arange(size, device="cuda", dtype=torch.float32)
    if case in ("vector-add", "pdl"):
        y = x * -2 + 3
        opts = {"USE_GDC": True, "launch_pdl": True} if case == "pdl" else {}
        return (x, y), (size,), opts, x + y
    if case == "dropout":
        keep = x.to(torch.int32).remainder(3) != 0
        return (x, keep.to(torch.int32)), (size, 0.5), {}, torch.where(keep, x * 2, 0)
    if case == "seeded-dropout":
        keep = _seeded_keep(size, 123, 0.5, x.device)
        return (x,), (size, 0.5, 123), {}, torch.where(keep, x * 2, 0)
    # These inputs have exact fp32 results on both libdevice and the reference.
    x = (x.remainder(3) - 1).contiguous()
    return (x,), (size,), {}, x.to(torch.float64).asin().float()


def _normalize_llir(text):
    return [line.strip() for line in text.splitlines()
            if line.strip() and not line.startswith((";", "source_filename ="))]


@pytest.mark.parametrize("case,tutorial,kernel_name", [
    ("vector-add", "01-vector-add", "add_kernel"),
    ("dropout", "04-low-memory-dropout", "_dropout"),
    ("seeded-dropout", "04-low-memory-dropout", "_seeded_dropout"),
    ("extern", "07-extern-functions", "asin_kernel"),
    ("pdl", "11-programmatic-dependent-launch", "add_kernel"),
], ids=["01-vector-add", "04-dropout", "04-seeded-dropout", "07-extern-functions",
        "11-programmatic-dependent-launch"])
def test_warpir_tutorial(monkeypatch, tmp_path, case, tutorial, kernel_name):
    if case == "pdl" and torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("programmatic dependent launch requires SM90 or later")

    kernel = _load_kernel(tutorial, kernel_name)
    inputs, rest, options, expected = _case_inputs(case)
    monkeypatch.setattr(knobs.compilation, "disable_line_info", True)

    def bypass_warpir(backend, stages, compiler_options, language, capability):
        del stages["warpir"]

    runs = {}
    for mode in ("warp", "baseline"):
        if mode == "baseline":
            monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", bypass_warpir)
        monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / f"{mode}-cache"))
        kernel.device_caches.clear()
        output = torch.full_like(expected, float("nan"))
        grid = (triton.cdiv(expected.numel(), BLOCK),)
        compiled = kernel[grid](*inputs, output, *rest, BLOCK_SIZE=BLOCK, **options)
        assert compiled.metadata.num_warps == 4
        runs[mode] = compiled.asm, output
        for stage in ("ttir", "warpir", "ttgir", "llir"):
            if stage in compiled.asm:
                (tmp_path / f"{mode}.{stage}").write_text(compiled.asm[stage], encoding="utf-8")

    (candidate, actual), (baseline, reference) = runs["warp"], runs["baseline"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(reference, expected, rtol=0, atol=0)
    assert "warpir" not in baseline
    for stage in ("warpir", "ttgir"):
        assert "warp.load" in candidate[stage]
        assert "warp.store" in candidate[stage]
    if case == "pdl":
        assert "griddepcontrol.wait" in candidate["ptx"]
        assert "griddepcontrol.launch_dependents" in candidate["ptx"]

    context = ir.context()
    ir.load_dialects(context)
    make_backend(triton.runtime.driver.active.get_current_target()).load_dialects(context)
    for stage in ("warpir", "ttgir"):
        source = tmp_path / f"warp.{stage}"
        parsed = ir.parse_mlir_module(str(source), context)
        assert parsed.verify()
        roundtrip = tmp_path / f"warp.roundtrip.{stage}"
        roundtrip.write_text(str(parsed), encoding="utf-8")
        assert ir.parse_mlir_module(str(roundtrip), context).verify()
    assert _normalize_llir(candidate["llir"]) == _normalize_llir(baseline["llir"])
