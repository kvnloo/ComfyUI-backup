import json

import pytest
import torch
from torch import nn

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ldm.minimax.model as h3  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.ops  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402

HIDDEN, FFN, T_DIM = 256, 512, 16


def make_block(dtype=torch.float32, quantized=False):
    torch.manual_seed(0)
    ops = comfy.ops.mixed_precision_ops({}, dtype) if quantized else comfy.ops.manual_cast
    kwargs = dict(dtype=dtype, device="cpu")
    shapes = h3.DiTBlock(HIDDEN, 4, HIDDEN // 4, FFN, T_DIM, 1e-6, 1e-6, operations=comfy.ops.manual_cast, **kwargs)
    state = {}
    for name, value in shapes.state_dict().items():
        value = torch.randn(value.shape) * (0.3 if "norm" in name else value.shape[-1] ** -0.5)
        value = (value + 1.0 if "norm" in name else value).to(dtype)
        if quantized and name.startswith("mlp."):
            weight = QuantizedTensor.from_float(value, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256)
            prefix = name.removesuffix("weight")
            state[prefix + "weight"] = weight._qdata
            state[prefix + "weight_scale"] = weight._params.scale
            conf = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256})
            state[prefix + "comfy_quant"] = torch.tensor(list(conf.encode()), dtype=torch.uint8)
        else:
            state[name] = value
    block = h3.DiTBlock(HIDDEN, 4, HIDDEN // 4, FFN, T_DIM, 1e-6, 1e-6, operations=ops, **kwargs)
    block.load_state_dict(state)
    if quantized:
        assert isinstance(block.mlp.fc2.weight, QuantizedTensor)
    return block.requires_grad_(False).eval()


def reference(block, x, t_emb, segments, attention):
    """The block as separate operations in float32 modulation math."""
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = block.adaln_proj(t_emb)
    rows = torch.empty(x.shape[0], dtype=torch.long)
    for a, b, row in segments:
        rows[a:b] = row
    h = block.norm1(x) * (1.0 + scale_a[rows]) + shift_a[rows]
    x = x + attention(h) * gate_a[rows]
    h = block.norm2(x) * (1.0 + scale_m[rows]) + shift_m[rows]
    fc1 = block.mlp.fc1(h)
    left, gate = fc1.chunk(2, dim=-1)
    out = block.mlp.fc2(nn.functional.silu(left) * gate)
    return x + out * gate_m[rows]


def fake_attention(h, rope_freqs=None, transformer_options=None):
    return torch.tanh(h) * 0.5


def segments_for(kind, rows):
    if kind == "uniform":
        return [(0, rows, 1)]
    if kind == "mixed":
        return [(0, 5, 1), (5, 9, 0), (9, 40, 3), (40, rows - 7, 0), (rows - 7, rows, 2)]
    levels = torch.zeros(rows - 40, dtype=torch.long)
    levels[(rows - 40) // 3:] = 4
    if kind == "scattered":
        levels = torch.randint(0, 6, (rows - 40,), generator=torch.Generator().manual_seed(1))
    return [(0, 40, 1), (40, rows, levels)]


@pytest.fixture(autouse=True)
def small_thresholds(monkeypatch):
    monkeypatch.setattr(h3, "MLP_FUSE_MIN_ROWS", 16)
    monkeypatch.setattr(h3, "MLP_CHUNK_TOKENS", 64)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("kind", ["uniform", "mixed", "runs", "scattered"])
@pytest.mark.parametrize("rows", [60, 201])
@pytest.mark.parametrize("quantized", [False, True])
def test_block_matches_separate_operations(kind, rows, split, quantized):
    block = make_block(quantized=quantized)
    x = torch.randn(rows, HIDDEN)
    t_emb = torch.randn(2, T_DIM)
    segments = segments_for(kind, rows)
    expected = reference(block, x, t_emb, segments, fake_attention)
    actual_segments = h3._uniform_segments(segments) if split else segments
    actual = block(x.clone(), t_emb, actual_segments, None, attention=fake_attention)
    if quantized:
        # a rounding difference before the INT8 input quantizer can move single values by one step
        assert (actual - expected).square().mean().sqrt() < 1e-3 * expected.square().mean().sqrt()
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_bf16_error_is_not_larger_than_with_separate_operations():
    exact_block = make_block()
    block = make_block(torch.bfloat16)
    x, t_emb = torch.randn(200, HIDDEN).bfloat16(), torch.randn(2, T_DIM).bfloat16()
    segments = segments_for("mixed", 200)
    exact_block.load_state_dict({k: v.float() for k, v in block.state_dict().items()})
    exact = reference(exact_block, x.float(), t_emb.float(), segments, fake_attention)
    separate = reference(block, x, t_emb, segments, fake_attention)
    fused = block(x.clone(), t_emb, segments, None, attention=fake_attention)
    assert (fused.float() - exact).square().mean() <= 1.05 * (separate.float() - exact).square().mean()


def test_uniform_segments_are_equivalent_and_bounded():
    rows = torch.tensor([3, 3, 3, 0, 0, 3])
    assert h3._uniform_segments([(0, 4, 1), (4, 10, rows)]) == [(0, 4, 1), (4, 7, 3), (7, 9, 0), (9, 10, 3)]
    noisy = torch.arange(200) % 2
    (a, b, kept), = h3._uniform_segments([(5, 205, noisy)])
    assert (a, b) == (5, 205) and kept is noisy


@pytest.mark.parametrize("max_rows", [50, 101, 201])
@pytest.mark.parametrize("kind", ["uniform", "mixed", "runs", "scattered"])
def test_pieces_cover_every_row_once(kind, max_rows):
    segments = segments_for(kind, 201)
    expected = torch.empty(201, dtype=torch.long)
    for a, b, row in segments:
        expected[a:b] = row
    seen, end = torch.empty(201, dtype=torch.long), 0
    for a, b, row, mixed in h3._mlp_pieces(segments, max_rows):
        assert a == end and 0 < b - a <= max_rows
        end = b
        if mixed is None:
            seen[a:b] = row
            continue
        inner = 0
        for i, j, r in mixed:
            assert i == inner
            inner = j
            seen[a + i:a + j] = r
        assert inner == b - a
    assert end == 201
    assert torch.equal(seen, expected)


@pytest.mark.parametrize("where", ["mlp", "norm2", "fc2"])
def test_hooks_see_the_module_output(where):
    block = make_block()
    x, t_emb, segments = torch.randn(80, HIDDEN), torch.randn(2, T_DIM), [(0, 80, 1)]
    module = block.mlp.fc2 if where == "fc2" else getattr(block, where)
    expected = reference(block, x, t_emb, segments, fake_attention)
    captured = []
    handle = module.register_forward_hook(lambda m, inputs, out: captured.append((inputs[0].clone(), out.clone())))
    actual = block(x.clone(), t_emb, segments, None, attention=fake_attention)
    handle.remove()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert sum(out.shape[0] for _, out in captured) == 80
    for inputs, out in captured:
        torch.testing.assert_close(out, module(inputs))


def test_replaced_mlp_forward_is_called_without_residual():
    block = make_block()
    calls = []

    def forward(x):
        calls.append(x.shape[0])
        return torch.zeros_like(x)

    block.mlp.forward = forward
    x = torch.randn(200, HIDDEN)
    out = block(x.clone(), torch.randn(2, T_DIM), [(0, 200, 0)], None, attention=lambda h, **kw: torch.zeros_like(h))
    assert calls == [100, 100]
    torch.testing.assert_close(out, x)


def test_weight_functions_reach_the_folded_norm():
    block = make_block()
    x, t_emb, segments = torch.randn(80, HIDDEN), torch.randn(2, T_DIM), [(0, 80, 1)]
    block.norm2.weight_function = [lambda w: w * 1.5]
    expected = reference(block, x, t_emb, segments, fake_attention)
    actual = block(x.clone(), t_emb, segments, None, attention=fake_attention)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_training_keeps_gradients(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "in_training", True)
    block = make_block()
    x = torch.randn(80, HIDDEN, requires_grad=True)
    out = block(x * 1.0, torch.randn(2, T_DIM), segments_for("runs", 80), None, attention=fake_attention)
    out.square().sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_block_replacements_receive_per_token_rows():
    model = h3.MiniMaxH3Model.__new__(h3.MiniMaxH3Model)
    nn.Module.__init__(model)
    seen = []

    class Block(nn.Module):
        def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
            seen.append(mod_segments)
            return x

    model.blocks = nn.ModuleList([Block(), Block()])
    model.rope_freqs = lambda position_ids, device: torch.zeros(6, 2)
    layout = type("Layout", (), {"position_ids": None})()
    rows = torch.tensor([0, 0, 3, 3])
    segments = [(0, 2, 1), (2, 6, rows)]
    replaced = []

    def replace(block_args, extra):
        replaced.append(block_args["mod_segments"])
        edited = [(a, b, r.flip(0) if torch.is_tensor(r) else r) for a, b, r in block_args["mod_segments"]]
        return extra["original_block"]({**block_args, "mod_segments": edited})

    options = {"patches_replace": {"dit": {("double_block", 1): replace}}}
    model._run_blocks(torch.zeros(6, HIDDEN), None, segments, layout, options)
    assert replaced[0][1][2] is rows
    assert seen == [[(0, 2, 1), (2, 4, 0), (4, 6, 3)], [(0, 2, 1), (2, 4, 3), (4, 6, 0)]]


def test_global_hook_observes_original_fc2_calls():
    block = make_block()
    seen = []

    def observe(module, inputs, output):
        if module is block.mlp.fc2:
            seen.append(output.shape[0])

    handle = nn.modules.module.register_module_forward_hook(observe)
    try:
        block(torch.randn(80, HIDDEN), torch.randn(2, T_DIM), [(0, 20, 0), (20, 80, 1)], None, attention=fake_attention)
    finally:
        handle.remove()
    assert seen == [40, 40]
