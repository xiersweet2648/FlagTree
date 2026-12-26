import ast
import re
from collections import Counter

import pytest
import torch
import triton
import triton.language as tl
from triton import knobs
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime._allocation import _allocator
from triton.tools.tensor_descriptor import TensorDescriptor

from test_warpir_tutorials_batch2 import TUTORIALS, _context, _normalize_llir, _run_paths
from test_warpir_tutorials_batch2 import pytestmark as pytestmark


def _load_native(tutorial, name):
    path = TUTORIALS / f"{tutorial}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    definitions = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        # Keep JIT helpers and metadata callbacks without running autotune or benchmarks.
        jit = [decorator for decorator in node.decorator_list
               if ast.unparse(decorator).split("(", 1)[0] == "triton.jit"]
        if jit or node.name in {"num_sms", "is_cuda", "_matmul_launch_metadata"}:
            node.decorator_list = jit
            definitions.append(node)
    scope = dict(__name__=tutorial.replace("-", "_"), __file__=str(path), torch=torch, triton=triton, tl=tl)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


@pytest.fixture
def hopper():
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("WGMMA and TMA expectations use the SM90 tutorial configurations")
    token = _allocator.set(lambda size, alignment, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
    try:
        yield torch.Generator(device="cuda").manual_seed(2026)
    finally:
        _allocator.reset(token)


def _normalize_ws_llir(text):
    # The native warp-specialization pass can emit two independent arrivals
    # in either order. Compare their offsets in a stable order only when the
    # arrivals are adjacent and use the same index, sync and predicate.
    llir = "\n".join(_normalize_llir(text))
    arrival = re.compile(
        r"(?P<ptr>%\d+) = getelementptr i64, ptr addrspace\(3\) getelementptr "
        r"\(i8, ptr addrspace\(3\) @global_smem, i32 (?P<offset>\d+)\), i32 (?P<index>%\d+)\n"
        r"(?P<addr>%\d+) = insertvalue \{ ptr addrspace\(3\), i32 \} undef, ptr addrspace\(3\) (?P=ptr), 0\n"
        r"(?P<bar>%\d+) = insertvalue \{ ptr addrspace\(3\), i32 \} (?P=addr), i32 0, 1\n"
        r"(?P<sync>tail call void @llvm\.nvvm\.barrier\.cta\.sync\.aligned\.count\(i32 \d+, i32 128\))\n"
        r'tail call void asm sideeffect "@\$0 mbarrier\.arrive\.shared::cta\.b64 _, \[\$1\], 128;", "b,r"'
        r"\(i1 (?P<active>%\d+), \{ ptr addrspace\(3\), i32 \} (?P=bar)\) #(?P<attrs>\d+)\b")
    uses = Counter(re.findall(r"%\d+", llir))
    arrivals = list(arrival.finditer(llir))
    edits = []
    end = 0
    for first, second in zip(arrivals, arrivals[1:]):
        if first.start() < end or first.end() + 1 != second.start():
            continue
        if any(first[key] != second[key] for key in ("index", "sync", "active", "attrs")):
            continue
        if any(uses[match[key]] != 2 for match in (first, second) for key in ("ptr", "addr", "bar")):
            continue
        end = second.end()
        if int(first["offset"]) > int(second["offset"]):
            edits.extend([(first.span("offset"), second["offset"]), (second.span("offset"), first["offset"])])
    for (start, end), offset in reversed(edits):
        llir = llir[:start] + offset + llir[end:]
    return llir.splitlines()


def _run_kernel(monkeypatch, tmp_path, kernel, launch, *, equal_llir=True, normalize_llir=_normalize_llir):
    def run():
        kernel.device_caches.clear()
        compiled, outputs = launch()
        return {"kernel": compiled}, outputs

    (warp, actual), (baseline, reference) = _run_paths(monkeypatch, tmp_path, run)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    candidate, baseline = warp["kernel"].asm, baseline["kernel"].asm
    assert "warpir" in candidate and "warpir" not in baseline
    if equal_llir:
        assert normalize_llir(candidate["llir"]) == normalize_llir(baseline["llir"])
    return candidate, baseline


@pytest.mark.parametrize("tma", [False, True], ids=["fp16", "tma-fp16"])
def test_grouped_gemm(monkeypatch, tmp_path, hopper, tma):
    name = "grouped_matmul_tma_kernel" if tma else "grouped_matmul_kernel"
    kernel = _load_native("08-grouped-gemm", name)
    sizes = [256, 128]
    a, b = ([torch.randn((n, n), device="cuda", dtype=torch.float16, generator=hopper) for n in sizes]
            for _ in range(2))
    dims = torch.tensor([[n, n, n] for n in sizes], device="cuda", dtype=torch.int32)
    sms = torch.cuda.get_device_properties("cuda").multi_processor_count

    def launch():
        c = [torch.full_like(x, float("nan")) for x in a]
        addr = [torch.tensor([x.data_ptr() for x in group], device="cuda", dtype=torch.int64)
                for group in (a, b, c)]
        strides = torch.tensor([[x.stride(0) for x in group] for group in zip(a, b, c)],
                               device="cuda", dtype=torch.int32)
        flags = {"FP8": False} if tma else {}
        compiled = kernel[(sms,)](*addr, dims, strides, len(sizes), BLOCK_SIZE_M=128,
                                  BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, NUM_SM=sms,
                                  num_warps=4, num_stages=3, **flags)
        return compiled, c

    warp, baseline = _run_kernel(monkeypatch, tmp_path, kernel, launch, equal_llir=tma)
    if tma:
        assert "ttng.async_tma_copy_global_to_local" in warp["ttgir"]
    else:
        assert all(op in warp["warpir"] for op in ("warp.load", "warp.store"))
        assert "warp.store" in warp["ttgir"]
        dots = [line for line in warp["ttgir"].splitlines() if "ttng.warp_group_dot " in line]
        assert dots and all(re.search(r": !ttg\.memdesc<.*> \* !ttg\.memdesc<", line) for line in dots)
        assert warp["cubin"] == baseline["cubin"]


@pytest.mark.parametrize("variant,flags", [
    pytest.param("", {}, id="matmul"),
    pytest.param("_persistent", {}, id="persistent-flatten"),
    pytest.param("_tma", dict(WARP_SPECIALIZE=False), id="host-tma"),
    pytest.param("_tma_persistent", dict(WARP_SPECIALIZE=False, EPILOGUE_SUBTILE=False), id="host-persistent"),
    pytest.param("_tma_persistent", dict(WARP_SPECIALIZE=False, EPILOGUE_SUBTILE=True), id="host-subtile"),
    pytest.param("_descriptor_persistent", dict(WARP_SPECIALIZE=False, EPILOGUE_SUBTILE=False, FLATTEN=True),
                 id="device-flatten"),
    pytest.param("_descriptor_persistent", dict(WARP_SPECIALIZE=True, EPILOGUE_SUBTILE=False, FLATTEN=False),
                 id="device-warp-specialize"),
])
def test_persistent_matmul(monkeypatch, tmp_path, hopper, variant, flags):
    kernel = _load_native("09-persistent-matmul", f"matmul_kernel{variant}")
    m = n = k = 256
    a, b = [torch.randn((256, 256), device="cuda", dtype=torch.float16, generator=hopper) for _ in range(2)]
    host_tma = variant.startswith("_tma")
    device_tma = variant == "_descriptor_persistent"
    sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    config = dict(BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, GROUP_SIZE_M=8,
                  num_warps=4, num_stages=3, **flags)
    if variant.endswith("_persistent"):
        config["NUM_SMS"] = sms
    grid = (min(sms, 4) if "NUM_SMS" in config else 4,)
    if not (host_tma or device_tma):
        b = b.T.contiguous()

    def launch():
        c = torch.full((m, n), float("nan"), device=a.device, dtype=a.dtype)
        if host_tma:
            c_tile_n = 64 if flags.get("EPILOGUE_SUBTILE") else 128
            compiled = kernel[grid](TensorDescriptor.from_tensor(a, [128, 64]),
                                    TensorDescriptor.from_tensor(b, [128, 64]),
                                    TensorDescriptor.from_tensor(c, [128, c_tile_n]),
                                    m, n, k, FP8_OUTPUT=False, **config)
        elif device_tma:
            compiled = kernel[grid](a, b, c, m, n, k, **config)
        else:
            compiled = kernel[grid](a, b, c, m, n, k, *a.stride(), *b.stride(), *c.stride(), **config)
        return compiled, c

    normalize_llir = _normalize_ws_llir if flags.get("WARP_SPECIALIZE") else _normalize_llir
    _run_kernel(monkeypatch, tmp_path, kernel, launch, normalize_llir=normalize_llir)


def _check_attention_backward(warp, baseline):
    # DQ's row statistics should load in the MMA slice layout and feed the
    # computation directly. DKDV should pipeline its column statistics in pairs.
    def statistics_layouts(text):
        direct_loads = re.findall(
            r'(?:tt\.load |"warp\.load"\().*tensor<128x!tt\.ptr<f32>, '
            r'#ttg\.slice<\{dim = 1, parent = (#mma\d+)\}>', text)
        async_copies = re.findall(
            r'ttg\.async_copy_global_to_local .*contiguity = 2 : i32.*'
            r'tensor<(16|32)x!tt\.ptr<f32>, #ttg\.slice<\{dim = 0, parent = (#mma\d+)\}>', text)
        return sorted(direct_loads), sorted(async_copies)

    direct_loads, async_copies = statistics_layouts(baseline["ttgir"])
    assert direct_loads and async_copies
    assert statistics_layouts(warp["ttgir"]) == (direct_loads, async_copies)
    assert not re.search(r'ttg\.convert_layout .*tensor<128x(?:f32|!tt\.ptr<f32>), #blocked\d*> '
                         r'-> tensor<128x.*#ttg\.slice<\{dim = 1, parent = #mma', warp["ttgir"])
    assert "ttng.warp_group_dot " in warp["ttgir"]
    assert warp["ptx"] == baseline["ptx"] and warp["cubin"] == baseline["cubin"]


@pytest.mark.parametrize("variant,stage", [
    pytest.param("_attn_fwd", 1, id="forward-noncausal"),
    pytest.param("_attn_fwd", 3, id="forward-causal"),
    pytest.param("_attn_bwd_preprocess", None, id="backward-preprocess"),
    pytest.param("_attn_bwd", None, id="backward"),
])
def test_fused_attention(monkeypatch, tmp_path, hopper, variant, stage):
    kernel = _load_native("06-fused-attention", variant)
    z, h, n, d = 1, 2, 256, 64
    scale = 0.5
    q, k, v, do = [torch.randn((z, h, n, d), device="cuda", dtype=torch.float16, generator=hopper) * 0.5
                   for _ in range(4)]

    if stage is not None:
        def launch():
            m = torch.full((z, h, n), float("nan"), device=q.device, dtype=torch.float32)
            out = torch.full_like(q, float("nan"))
            descriptors = [TensorDescriptor.from_tensor(x.view(z * h * n, d), [block, d])
                           for x, block in zip((q, k, v, out), (128, 64, 64, 128))]
            compiled = kernel[(n // 128, z * h, 1)](
                scale, m, z, h, *descriptors, N_CTX=n, HEAD_DIM=d, BLOCK_M=128,
                BLOCK_N=64, FP8_OUTPUT=False, STAGE=stage, warp_specialize=False,
                IS_HOPPER=True, num_warps=4, num_stages=2)
            return compiled, (out, m)
    else:
        logits = (q.float() @ k.float().transpose(-2, -1)) * scale
        logits.masked_fill_(~torch.ones((n, n), device=q.device, dtype=torch.bool).tril(), float("-inf"))
        rcp_ln2 = 1.4426950408889634
        m = (logits.logsumexp(-1) * rcp_ln2).contiguous()
        o = (logits.softmax(-1) @ v.float()).half().contiguous()
        delta = (o.float() * do.float()).sum(-1).contiguous()
        scaled_k = k * (scale * rcp_ln2)

        def launch():
            if variant == "_attn_bwd_preprocess":
                out = torch.full_like(m, float("nan"))
                compiled = kernel[(n // 128, z * h)](o, do, out, z, h, n, BLOCK_M=128,
                                                      HEAD_DIM=d, num_warps=4)
                return compiled, out
            dq, dk, dv = [torch.full_like(q, float("nan")) for _ in range(3)]
            compiled = kernel[(n // 128, 1, z * h)](
                q, scaled_k, v, scale, do, dq, dk, dv, m, delta, *q.stride(), h, n,
                BLOCK_M1=32, BLOCK_N1=128, BLOCK_M2=128, BLOCK_N2=32,
                BLK_SLICE_FACTOR=2, HEAD_DIM=d, num_warps=4, num_stages=3)
            return compiled, (dq, dk, dv)

    warp, baseline = _run_kernel(monkeypatch, tmp_path, kernel, launch)
    assert all("warp.store" in warp[stage] for stage in ("warpir", "ttgir"))
    if stage is None:
        assert "warp.load" in warp["warpir"]
    if variant == "_attn_bwd":
        _check_attention_backward(warp, baseline)


class _ReachedPTX(Exception):
    """Stop the offline compile after emitting PTX."""


@pytest.mark.parametrize("nvfp4", [False, True], ids=["mxfp8", "nvfp4"])
def test_block_scaled_matmul_sm100(monkeypatch, tmp_path, nvfp4):
    kernel = _load_native("10-block-scaled-matmul", "block_scaled_matmul_kernel")
    block_m, block_n, block_k = 128, 256, 256 if nvfp4 else 128
    vec, pack = (16, 2) if nvfp4 else (32, 1)
    rep_m, rep_n, rep_k = block_m // 128, block_n // 128, block_k // vec // 4
    elem, scale = ("u8", "fp8e4nv") if nvfp4 else ("fp8e4nv", "u8")

    def desc(dtype, *dims):
        return f"tensordesc<{dtype}{list(dims)}>"

    signature = {
        "a_desc": desc(elem, block_m, block_k // pack),
        "a_scale_desc": desc(scale, 1, rep_m, rep_k, 2, 256),
        "b_desc": desc(elem, block_n, block_k // pack),
        "b_scale_desc": desc(scale, 1, rep_n, rep_k, 2, 256),
        "c_desc": desc("fp16", block_m, block_n),
    }
    constants = dict(M=256, N=256, K=512, output_type=1, ELEM_PER_BYTE_A=pack, ELEM_PER_BYTE_B=pack,
                     VEC_SIZE=vec, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
                     rep_m=rep_m, rep_n=rep_n, rep_k=rep_k, NUM_STAGES=4)
    signature.update(dict.fromkeys(constants, "constexpr"))
    monkeypatch.setattr(knobs.compilation, "disable_line_info", True)
    results = {}
    for mode in ("warp", "baseline"):
        asm = results[mode] = {}

        def capture(stage, compile_stage):
            def run(module, metadata):
                result = compile_stage(module, metadata)
                asm[stage] = str(result)
                if stage == "ptx":
                    raise _ReachedPTX
                return result
            return run

        def inspect_stages(backend, stages, compiler_options, language, capability):
            assert "warpir" in stages
            if mode == "baseline":
                del stages["warpir"]
            del stages["cubin"]
            for stage in ("warpir", "ttgir", "llir", "ptx"):
                if stage in stages:
                    stages[stage] = capture(stage, stages[stage])

        monkeypatch.setattr(knobs.cache, "dir", str(tmp_path / f"{mode}-cache"))
        monkeypatch.setattr(knobs.runtime, "add_stages_inspection_hook", inspect_stages)
        with pytest.raises(_ReachedPTX):
            triton.compile(ASTSource(kernel, signature, constexprs=constants),
                           target=GPUTarget("cuda", 100, 32), options={"num_warps": 4, "num_stages": 4})

    warp, baseline = results["warp"], results["baseline"]
    context = _context()
    for mode, asm in results.items():
        for stage in ("warpir", "ttgir"):
            if stage not in asm:
                assert mode == "baseline" and stage == "warpir"
                continue
            path = tmp_path / f"{mode}.{stage}"
            path.write_text(asm[stage], encoding="utf-8")
            parsed = ir.parse_mlir_module(str(path), context)
            assert parsed.verify()
            path.write_text(str(parsed), encoding="utf-8")
            assert ir.parse_mlir_module(str(path), context).verify()
    assert _normalize_llir(warp["llir"]) == _normalize_llir(baseline["llir"])
    assert warp["ptx"] == baseline["ptx"]
