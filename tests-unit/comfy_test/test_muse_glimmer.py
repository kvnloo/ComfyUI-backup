"""Self-contained unit tests for Muse-Glimmer-1.5-30B text encoder, per-block graphs, and bundled DFlash2."""

import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True
    torch.set_num_threads(2)

import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.model_prefetch  # noqa: E402
import comfy.model_state  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
from comfy.text_encoders import gemma4, llama, muse_glimmer as muse  # noqa: E402
from comfy.text_encoders.dflash import DFlash  # noqa: E402
from comfy.text_encoders.token_stream import stream_generated_tokens  # noqa: E402


def _mini_config(sliding_window=8, num_hidden_layers=4):
    return muse.MuseGlimmerConfig(
        hidden_size=64,
        intermediate_size=128,
        vocab_size=97,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=sliding_window,
        stop_tokens=[],
    )


def _mini_dflash_config(cfg, sliding_window=16, target_layer_ids=(0, 2)):
    return {
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "mlp_activation": "silu",
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "num_hidden_layers": 2,
        "num_target_layers": cfg.num_hidden_layers,
        "vocab_size": cfg.vocab_size,
        "sliding_window": sliding_window,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_parameters": {"rope_theta": cfg.rope_theta},
        "dflash_config": {
            "block_size": 16,
            "conv_group_size": 4,
            "conv_kernel_size": 2,
            "selector_rank": 8,
            "selector_top_k": 16,
            "mask_token_id": cfg.vocab_size - 1,
            "target_layer_ids": list(target_layer_ids),
        },
    }


def _mini_model(dtype, sliding_window=8, seed=42, with_dflash=False, dflash_window=16):
    torch.manual_seed(seed)
    cfg = _mini_config(sliding_window=sliding_window)
    cfg_dict = dataclasses.asdict(cfg)
    if with_dflash:
        cfg_dict["dflash"] = _mini_dflash_config(cfg, sliding_window=dflash_window)
    model = muse.MuseGlimmer30B(cfg_dict, dtype, "cpu", comfy.ops.manual_cast)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.startswith("model.") and "layernorm.weight" in name:
                param.uniform_(-0.15, 0.15)
            elif name.endswith("norm.weight"):
                param.uniform_(0.85, 1.15)
            else:
                param.normal_(0.0, 0.05)
    return model, cfg


def _all_logits(model, hidden):
    cfg = model.model.config
    logits = model.model.lm_head(hidden) * cfg.output_multiplier
    return torch.tanh(logits / cfg.final_logit_softcapping) * cfg.final_logit_softcapping


def test_detect_and_normalize_state_dict():
    stripped = {
        "model.layers.0.self_attn.gate_proj.weight": torch.empty(4, 2),
        "model.layers.0.post_feedforward_layernorm.weight": torch.empty(2),
        "model.norm.weight": torch.empty(2),
        "lm_head.weight": torch.empty(8, 2),
        "dflash.fc.weight": torch.empty(2, 4),
    }
    hf = {
        "model.language_model.layers.0.self_attn.gate_proj.weight": torch.empty(4, 2),
        "model.language_model.layers.0.post_feedforward_layernorm.weight": torch.empty(2),
        "model.language_model.norm.weight": torch.empty(2),
        "lm_head.weight": torch.empty(8, 2),
        "dflash.fc.weight": torch.empty(2, 4),
    }

    assert muse.is_muse_state_dict(stripped)
    assert muse.is_muse_state_dict(hf)
    assert comfy.sd.detect_te_model(stripped) == comfy.sd.TEModel.MUSE_GLIMMER_30B
    assert comfy.sd.detect_te_model(hf) == comfy.sd.TEModel.MUSE_GLIMMER_30B

    norm_stripped = muse.normalize_state_dict(stripped)
    norm_hf = muse.normalize_state_dict(hf)
    expected_keys = {
        "model.layers.0.self_attn.gate_proj.weight",
        "model.layers.0.post_feedforward_layernorm.weight",
        "model.norm.weight",
        "model.lm_head.weight",
        "dflash.fc.weight",
    }
    assert set(norm_stripped.keys()) == expected_keys
    assert set(norm_hf.keys()) == expected_keys

    partial = {"model.layers.0.self_attn.gate_proj.weight": torch.empty(4, 2)}
    assert not muse.is_muse_state_dict(partial)
    assert comfy.sd.detect_te_model(partial) != comfy.sd.TEModel.MUSE_GLIMMER_30B
    assert comfy.sd.detect_te_model({"model.layers.0.post_feedforward_layernorm.weight": torch.empty(2)}) == comfy.sd.TEModel.GEMMA_2_2B
    assert comfy.sd.detect_te_model({"text_model.encoder.layers.0.mlp.fc1.weight": torch.empty(2)}) == comfy.sd.TEModel.CLIP_L
    # Negative disambiguation across Llama / Mistral / Qwen / Gemma3 / Gemma4 shapes.
    for negative in (
        {"model.layers.0.self_attn.q_proj.weight": torch.empty(4, 2), "model.norm.weight": torch.empty(2)},
        {"model.layers.0.self_attn.q_proj.weight": torch.empty(4, 2), "model.layers.0.self_attn.q_norm.weight": torch.empty(2), "model.norm.weight": torch.empty(2)},
        {"model.layers.0.linear_attn.in_proj_qkv.weight": torch.empty(4, 2), "model.norm.weight": torch.empty(2)},
        {"model.layers.0.post_feedforward_layernorm.weight": torch.empty(2), "model.layers.0.self_attn.q_norm.weight": torch.empty(2), "model.norm.weight": torch.empty(2)},
    ):
        assert not muse.is_muse_state_dict(negative)
        assert comfy.sd.detect_te_model(negative) != comfy.sd.TEModel.MUSE_GLIMMER_30B


def test_checkpoint_config_ensures_eot_stop_token():
    def _encode(cfg):
        return {"muse_glimmer_config": torch.tensor(list(json.dumps(cfg).encode("utf-8")), dtype=torch.uint8)}

    assert muse.checkpoint_config({}) is None

    sd = _encode({"hidden_size": 64, "stop_tokens": [200001]})
    cfg = muse.checkpoint_config(sd)
    assert "muse_glimmer_config" not in sd
    assert cfg["stop_tokens"] == [200001, 200008]

    assert muse.checkpoint_config(_encode({"hidden_size": 64, "stop_tokens": []}))["stop_tokens"] == [200001, 200008]
    assert muse.checkpoint_config(_encode({"hidden_size": 64}))["stop_tokens"] == [200001, 200008]
    assert muse.checkpoint_config(_encode({"hidden_size": 64, "stop_tokens": [200001, 200008]}))["stop_tokens"] == [200001, 200008]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_cached_decode_and_ring_kv_wrap(dtype):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(dtype, sliding_window=8)
            prefill = 6
            decode = 10  # total 16 > sliding_window=8, exercising RingKV wrap-around
            ids = torch.arange(prefill + decode)[None] % cfg.vocab_size

            full_hidden, _ = model(ids)
            full_logits = _all_logits(model, full_hidden)

            cache = model.init_kv_cache(1, prefill + decode + 2, "cpu", dtype)
            for idx in (0, 1, 2):
                assert isinstance(cache[idx], gemma4.RingKV)
                assert cache[idx].key.shape[2] == cfg.sliding_window
            assert isinstance(cache[3], llama.FixedKV) and not isinstance(cache[3], gemma4.RingKV)
            assert cache[3].key.shape[2] == prefill + decode + 2

            h, _, cache = model(ids[:, :prefill], past_key_values=cache)
            prefill_diff = (_all_logits(model, h).float() - full_logits[:, :prefill].float()).abs().max().item()
            assert prefill_diff < (1e-5 if dtype == torch.float32 else 5e-3)

            for step in range(decode):
                tok = ids[:, prefill + step : prefill + step + 1]
                h, _, cache = model(tok, past_key_values=cache)
                step_logits = model.logits(h).float()
                ref_logits = full_logits[:, prefill + step : prefill + step + 1].float()
                diff = (step_logits - ref_logits).abs().max().item()
                assert diff < (1e-5 if dtype == torch.float32 else 1e-2)
                assert step_logits.argmax(-1).item() == ref_logits.argmax(-1).item()

            assert all(kv.index == prefill + decode for kv in cache)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_per_block_graph_path_exact_parity_vs_eager(dtype):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            m_eager, cfg = _mini_model(dtype, sliding_window=8, seed=123)
            m_graph, _ = _mini_model(dtype, sliding_window=8, seed=123)
            m_eager.model.graph_dynamic_vbar_blocks = False
            m_graph.model.graph_dynamic_vbar_blocks = True

            prefill = 6
            decode = 14  # crosses sliding_window=8 wrap boundary twice
            ids = torch.arange(prefill)[None] % cfg.vocab_size
            embeds = m_eager.get_input_embeddings()(ids).to(dtype)

            eager_tokens = m_eager.generate(embeds.clone(), do_sample=False, max_length=decode, execution_dtype=dtype, mtp=False)
            graph_tokens = m_graph.generate(embeds.clone(), do_sample=False, max_length=decode, execution_dtype=dtype, mtp=False)
            assert graph_tokens == eager_tokens

            # Direct forward with decode_buffers + precomputed freqs_cis (exact Llama2_ / BaseGenerate contract)
            cap = prefill + decode + 4
            ce = m_eager.init_kv_cache(1, cap, "cpu", dtype)
            cg = m_graph.init_kv_cache(1, cap, "cpu", dtype)
            decode_bufs = m_graph.model.init_decode_buffers(1, "cpu", dtype)
            rope = llama.rope_matrix(m_graph.model.compute_freqs_cis(torch.arange(cap, dtype=torch.float).unsqueeze(0), "cpu"))

            he, _, ce = m_eager(ids, past_key_values=ce)
            hg, _, cg = m_graph(ids, past_key_values=cg)
            assert torch.equal(he, hg)

            for step in range(decode):
                tok = m_eager.logits(he).argmax(-1)
                he, _, ce = m_eager(tok, past_key_values=ce)
                pos = prefill + step
                hg, _, cg = m_graph(tok, past_key_values=cg, decode_buffers=decode_bufs, freqs_cis=rope[:, :, pos:pos + 1])
                diff = (m_eager.logits(he).float() - m_graph.logits(hg).float()).abs().max().item()
                assert diff < (1e-5 if dtype == torch.float32 else 1e-2)
                assert m_eager.logits(he).argmax(-1).item() == m_graph.logits(hg).argmax(-1).item()
            assert all(kv.index == prefill + decode for kv in cg)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_muse_norm_centered_weight_updates():
    norm = muse.MuseNorm(64, 1e-5, centered=True, device="cpu", dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.uniform_(-0.15, 0.15)

    with torch.no_grad():
        x = torch.randn(1, 3, 64, dtype=torch.bfloat16)
        y1 = norm(x)
        expected1 = F.rms_norm(x.float(), (64,), norm.weight.float() + 1.0, 1e-5).to(torch.bfloat16)
        assert torch.equal(y1, expected1)

        # In-place mutation is reflected immediately.
        norm.weight.add_(0.25)
        y2 = norm(x)
        expected2 = F.rms_norm(x.float(), (64,), norm.weight.float() + 1.0, 1e-5).to(torch.bfloat16)
        assert torch.equal(y2, expected2)

        # ComfyUI copy_to_param (mutates .data without changing _version or id) is reflected immediately.
        patched = torch.full((64,), 0.75, dtype=torch.bfloat16)
        comfy.utils.copy_to_param(norm, "weight", patched)
        y3 = norm(x)
        expected3 = F.rms_norm(x.float(), (64,), patched.float() + 1.0, 1e-5).to(torch.bfloat16)
        assert torch.equal(y3, expected3)

        # load_state_dict and inference-mode parameter replacement are reflected immediately.
        norm.load_state_dict({"weight": torch.zeros(64, dtype=torch.bfloat16)})
        expected_zero = F.rms_norm(x.float(), (64,), torch.ones(64, dtype=torch.float32), 1e-5).to(torch.bfloat16)
        assert torch.equal(norm(x), expected_zero)

        with torch.inference_mode():
            inf_w = torch.full((64,), 0.5, dtype=torch.bfloat16)
        norm.weight = torch.nn.Parameter(inf_w, requires_grad=False)
        expected_inf = F.rms_norm(x.float(), (64,), torch.full((64,), 1.5, dtype=torch.float32), 1e-5).to(torch.bfloat16)
        assert torch.equal(norm(x), expected_inf)


@pytest.mark.parametrize("sliding_window,prefill_len", [
    (64, 5),   # seq_len < sliding_window (unwrapped RingKV)
    (8, 10),   # seq_len > sliding_window (wrapped RingKV across multiple full wraps!)
    (8, 5),    # starts unwrapped, wraps mid-generation during partial-accept rollbacks!
])
@pytest.mark.parametrize("mode,accepted", [
    ("dflash8", 0),
    ("dflash8", 3),
    ("dflash8", 7),
    ("dflash16", 0),
    ("dflash16", 5),
    ("dflash16", 15),
])
def test_dflash_partial_acceptance_rollback_exact_parity_short_and_wrapped_ring_kv(sliding_window, prefill_len, mode, accepted):
    """Critical mathematical invariant: verifying M=8/M=16 tokens and rolling back M-k rejected
    slots on BOTH FixedKV and wrapped RingKV (seq_len > sliding_window) MUST produce 100% exact
    token-for-token parity vs M=1 target-only decode."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=sliding_window, seed=77)
            ids = (torch.arange(prefill_len)[None] * 3 + 1) % cfg.vocab_size
            embeds = model.get_input_embeddings()(ids).float()
            settings = dict(do_sample=False, repetition_penalty=1.15, presence_penalty=0.25, execution_dtype=torch.float32)
            expected = model.generate(embeds.clone(), max_length=28, mtp=False, **settings)

            rows = 16 if mode == "dflash16" else 8
            calls = []

            class ControlledDraft:
                window = 16
                mask_token_id = cfg.vocab_size - 1
                target_layers = [1, 3]

                def init_cache(self, batch, device, dtype, block_size):
                    return []

                def __call__(self, x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None):
                    start = pos - prefill_len + 1
                    draft_len = x.shape[1] - 1
                    tokens = (expected[start:start + draft_len] + [0] * draft_len)[:draft_len]
                    if accepted < draft_len:
                        tokens[accepted] = (tokens[accepted] + 1) % cfg.vocab_size
                    calls.append((pos, context_length))
                    return torch.tensor([tokens], device=x.device)

            model.dflash = ControlledDraft()
            actual = model.generate(embeds.clone(), max_length=28, mtp=mode, **settings)
            assert actual == expected
            assert all(b[0] - a[0] == accepted + 1 for a, b in zip(calls, calls[1:]))

            # Exact length cutoffs and stop-token rollback.
            for length in (0, 1, 2, rows - 1, rows, rows + 1):
                assert model.generate(embeds.clone(), max_length=length, mtp=mode, **settings) == expected[:length]
            stop = expected[11]
            assert model.generate(embeds.clone(), max_length=28, stop_tokens=[stop], mtp=mode, **settings) == expected[:expected.index(stop) + 1]
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("sliding_window", [64, 8])
@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("mode", ["dflash8", "dflash16", "dflash auto"])
def test_real_dflash_drafter_exact_parity_and_streaming(monkeypatch, sliding_window, sampled, mode):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        def draw(weights, num_samples, generator=None):
            return ((weights.cumsum(-1) / weights.sum(-1, keepdim=True)) < 0.73).sum(-1, keepdim=True)

        monkeypatch.setattr(torch, "multinomial", draw)
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=sliding_window, seed=314, with_dflash=True, dflash_window=16)
            embeds = model.get_input_embeddings()(torch.arange(10)[None] % cfg.vocab_size).float()
            settings = dict(
                do_sample=sampled, max_length=30, execution_dtype=torch.float32,
                repetition_penalty=1.2, presence_penalty=0.4,
                temperature=0.7, top_k=7, top_p=0.95, min_p=0.05,
            )
            expected = model.generate(embeds.clone(), mtp=False, **settings)
            prefixes = []
            with stream_generated_tokens(lambda ids: prefixes.append(ids.copy())):
                actual = model.generate(embeds.clone(), mtp=mode, **settings)
            assert actual == expected
            assert prefixes[-1] == expected
            assert all(ids == expected[:len(ids)] for ids in prefixes)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("mode,slots,length,switches", [
    ("dflash auto", 16, 1152, [8]),
    ("dflash auto", 16, 1153, [8, 16, 8, 16]),
    ("dflash8", 16, 1153, [8]),
    ("dflash16", 16, 1153, [16]),
    ("dflash auto", 8, 1153, [8]),
])
def test_dflash_auto_depth_switches_preserve_wrapped_ring_kv_and_graph_owners(monkeypatch, mode, slots, length, switches):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        monkeypatch.setattr(muse, "MUSE_SPEC_ROWS", slots)
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=2026)
            embeds = target.get_input_embeddings()(torch.arange(5)[None]).float()
            expected = target.generate(embeds.clone(), max_length=length, stop_tokens=[], do_sample=False, execution_dtype=torch.float32, mtp=False)

            observed = []
            calls = 0

            class Draft:
                window = 16
                mask_token_id = 0
                target_layers = [1, 3]

                def init_cache(self, batch, device, dtype, block_size):
                    return [torch.full((2, batch, 1, self.window + block_size, 1), -1, device=device, dtype=dtype)]

                def __call__(self, x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None):
                    nonlocal calls
                    rows = x.shape[1]
                    if not observed or observed[-1] != rows:
                        observed.append(rows)
                    capacity = self.window + rows
                    start = pos - context_length
                    if calls:
                        for p in range(max(0, start - self.window + 1), start):
                            assert torch.all(cache[0][:, :, :, p % capacity] == p)
                    for p in range(start, start + context.shape[1]):
                        cache[0][:, :, :, p % capacity].fill_(p)
                    index = pos - embeds.shape[1] + 1
                    tokens = (expected[index:index + rows - 1] + [0] * rows)[:rows - 1]
                    if 16 <= calls < 32:
                        tokens[0] = (tokens[0] + 1) % cfg.vocab_size
                    calls += 1
                    return torch.tensor([tokens], device=x.device)

            target.dflash = Draft()
            verify_owners = []
            pop = comfy.model_prefetch.prefetch_queue_pop

            def record_pop(queue, device, module, *args, **kwargs):
                if kwargs.get("enable_graph") and kwargs.get("malloc_scope") == "block":
                    verify_owners.append(module)
                return pop(queue, device, module, *args, **kwargs)

            monkeypatch.setattr(comfy.model_prefetch, "prefetch_queue_pop", record_pop)
            actual = target.generate(embeds.clone(), max_length=length, stop_tokens=[], do_sample=False, execution_dtype=torch.float32, mtp=mode)
            assert actual == expected
            assert observed == switches
            first_owners = verify_owners[::len(target.model.layers)]
            owner_switches = [owner for i, owner in enumerate(first_owners) if i == 0 or owner is not first_owners[i - 1]]
            assert len(owner_switches) == len(switches)
            if len(switches) > 1:
                assert owner_switches[0] is owner_switches[2]
                assert owner_switches[1] is owner_switches[3]
            if mode == "dflash auto" and slots >= 16:
                assert all(owner not in target.model.layers for owner in verify_owners)
            else:
                assert set(verify_owners) == set(target.model.layers)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("mode", [False, "dflash8", "dflash16", "dflash auto"])
def test_saved_model_state_continuation_across_wrapped_ring_kv(monkeypatch, tmp_path, mode):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=808, with_dflash=True, dflash_window=16)
            embeds = target.get_input_embeddings()(torch.arange(6)[None]).float()
            settings = dict(do_sample=False, execution_dtype=torch.float32, repetition_penalty=1.2, presence_penalty=0.5)
            expected = target.generate(embeds.clone(), max_length=24, mtp=False, **settings)

            for cutoff in (2, 7, 11):  # crosses sliding_window=8 before & after cutoff!
                path = str(tmp_path / f"{mode}_{cutoff}.safetensors")
                state = comfy.model_state.ModelState.open(path)
                first = target.generate(embeds.clone(), max_length=cutoff, mtp=mode, model_state=state, **settings)
                assert state.metadata["length"] == embeds.shape[1] + cutoff - 1
                state.flush()
                state.save(path)

                saved = comfy.model_state.ModelState.open(path, create="never")
                pending = target.model.embed_tokens(torch.tensor([saved.metadata["pending"]]))
                rest = target.generate(
                    pending, max_length=24 - cutoff, mtp=mode, model_state=saved,
                    position_ids=torch.tensor([[saved.metadata["position"]]]), **settings,
                )
                saved.release()
                assert first + rest == expected
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("mode", [False, True, "dflash8", "dflash16", "dflash auto"])
def test_dynamic_vram_units_and_inactive_drafter_exclusion(mode):
    target, _ = _mini_model(torch.float32, sliding_window=8, seed=55, with_dflash=True)
    target.generation_mode = mode
    modules = {m for root in target.get_dynamic_vram__modules() for m in root.modules()}
    patcher = comfy.model_patcher.ModelPatcher(target, torch.device("cpu"), torch.device("cpu"))
    loading = patcher._load_list(for_dynamic=True, default_device=torch.device("cpu"), modules=modules)
    loaded = {entry[-2] for entry in loading}
    using_dflash = mode in muse.DFLASH_MODES

    assert (target.dflash.fc in loaded) == using_dflash
    assert (target.dflash.layers[0].attention_conv.kernel_projection in loaded) == using_dflash
    assert target.model.embed_tokens in loaded
    assert target.model.lm_head in loaded

    units, last = target.get_dynamic_vram__units()
    assert last == [target.model.embed_tokens]
    assert units[0][0] is target.model.lm_head
    if using_dflash:
        assert target.dflash.norm in units[0] and target.dflash.candidate_selector in units[0]
        assert units[1] == [target.dflash.fc, target.dflash.hidden_norm]
        assert units[2:2 + len(target.dflash.layers)] == list(target.dflash.layers)
        assert units[2 + len(target.dflash.layers):] == list(target.model.layers)
    else:
        assert units[0] == [target.model.lm_head]
        assert units[1:] == list(target.model.layers)
    assert all(m in modules for unit in units + last for root in (unit if isinstance(unit, (list, tuple)) else [unit]) for m in root.modules())


def test_dflash_errors_without_drafter_or_m16_support(monkeypatch):
    target, _ = _mini_model(torch.float32, sliding_window=8, seed=11, with_dflash=False)
    embeds = torch.zeros(1, 2, 64)
    for mode in muse.DFLASH_MODES:
        with pytest.raises(ValueError, match="no DFlash drafter"):
            target.generate(embeds, mtp=mode)
    target.dflash = object()
    monkeypatch.setattr(muse, "MUSE_SPEC_ROWS", 8)
    with pytest.raises(ValueError, match="sixteen-row"):
        target.generate(embeds, mtp="dflash16")


def test_muse_spec_rows_unlocked_when_llama_spec_rows_is_8(monkeypatch):
    """Pure-attention Muse-Glimmer must allow dflash16/dflash_tree24/32 even when
    comfy_kitchen.gated_delta_slot_max (llama.SPEC_ROWS) is 8 (e.g. RTX 3060 / Ampere)."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        monkeypatch.setattr(muse, "SPEC_ROWS", 8)
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=8, seed=3060, with_dflash=True, dflash_window=16)
            embeds = model.get_input_embeddings()(torch.arange(6)[None]).float()
            expected = model.generate(embeds.clone(), max_length=20, do_sample=False, execution_dtype=torch.float32, mtp=False)
            for mode in ("dflash16", "dflash_tree24", "dflash_tree32"):
                assert model.generate(embeds.clone(), max_length=20, do_sample=False, execution_dtype=torch.float32, mtp=mode) == expected
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("length", [8, 16, 24, 32])
@pytest.mark.parametrize("masked_tree", [False, True])
def test_gqa_spec_attend_matches_standard_attend(dtype, length, masked_tree):
    """Head-folded GQA verify attention matches standard attend() across chain & tree masks."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        torch.manual_seed(404)
        cfg = _mini_config(sliding_window=32)
        attn = muse.MuseGlimmerAttention(cfg, index=0, device="cpu", dtype=dtype, operations=comfy.ops.manual_cast)
        cap = 64
        q = torch.randn(1, cfg.num_attention_heads, length, cfg.head_dim, dtype=dtype)
        k = torch.randn(1, cfg.num_key_value_heads, cap, cfg.head_dim, dtype=dtype)
        v = torch.randn(1, cfg.num_key_value_heads, cap, cfg.head_dim, dtype=dtype)
        past = 20
        slots = torch.arange(cap)
        if masked_tree:
            # Arbitrary tree ancestor mask on slots [past : past + length] plus committed prefix [0 : past].
            allowed = torch.zeros((length, cap), dtype=torch.bool)
            allowed[:, :past] = True
            for r in range(length):
                allowed[r, past + r] = True
                if r > 0:
                    allowed[r, past] = True
                    allowed[r, past + r // 2] = True
        else:
            query_pos = torch.arange(past, past + length)
            allowed = slots[None, :] <= query_pos[:, None]
        mask = torch.zeros((1, 1, length, cap), dtype=dtype).masked_fill_(~allowed.view(1, 1, length, cap), float("-inf"))

        ref = attn.attend(q, k, v, mask)
        got = attn._gqa_spec_attend(q, k, v, mask)
        diff = (ref.float() - got.float()).abs().max().item()
        assert diff < (1e-5 if dtype == torch.float32 else 2e-2), f"dtype={dtype} len={length} tree={masked_tree} diff={diff}"
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("with_dflash", [False, True])
@pytest.mark.parametrize("quantized_dflash", [False, True])
def test_load_clip_end_to_end_with_bundled_dflash(tmp_path, with_dflash, quantized_dflash):
    if quantized_dflash and not with_dflash:
        pytest.skip("quantized_dflash requires with_dflash")
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            ckpt_dtype = torch.bfloat16 if quantized_dflash else torch.float32
            model, cfg = _mini_model(ckpt_dtype, sliding_window=8, seed=99, with_dflash=with_dflash, dflash_window=16)
            sd = {k: v.clone() for k, v in model.state_dict().items()}
            if quantized_dflash:
                sd["dflash.fc.weight"] = torch.randint(-128, 128, (cfg.hidden_size, cfg.hidden_size), dtype=torch.int8)
                sd["dflash.fc.weight_s_rel"] = torch.full((cfg.hidden_size, cfg.hidden_size * 2 // 16), 0.5, dtype=torch.float8_e4m3fn)
                sd["dflash.fc.weight_s_channel"] = torch.ones(cfg.hidden_size)
                sd["dflash.fc.comfy_quant"] = torch.tensor(list(json.dumps({
                    "format": "asym_w4a8_int8", "group_size": 16, "convrot_groupsize": 64,
                }).encode()), dtype=torch.uint8)
            sd["muse_glimmer_config"] = torch.tensor(
                list(json.dumps(dataclasses.asdict(cfg)).encode("utf-8")), dtype=torch.uint8
            )
            tok = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2, "<|eot|>": 3}, unk_token="[UNK]"))
            sd["tokenizer_json"] = torch.tensor(list(tok.to_str().encode("utf-8")), dtype=torch.uint8)

            path = tmp_path / "muse_bundled.safetensors"
            save_file(sd, path)

            clip = comfy.sd.load_clip(
                [str(path)],
                model_options={"load_device": torch.device("cpu"), "offload_device": torch.device("cpu"), "dtype": ckpt_dtype},
                disable_dynamic=True,
            )
            restored = clip.cond_stage_model.muse_glimmer.transformer
            assert isinstance(restored, muse.MuseGlimmer30B)
            assert (isinstance(restored.dflash, DFlash)) == with_dflash
            if with_dflash:
                assert restored.dflash.mask_token_id == cfg.vocab_size - 1
                assert restored.dflash.target_layers == [1, 3]
            if quantized_dflash:
                assert restored.dflash.fc.comfy_gemv_optimized
                assert restored.dflash.fc.quant_format == "asym_w4a8_int8"

            tokens = clip.tokenize("hello world")
            assert "muse_glimmer" in tokens
            encoded = clip.encode_from_tokens(tokens)
            assert encoded.shape[-1] == cfg.hidden_size
            assert torch.isfinite(encoded).all()

            gen_base = clip.generate(tokens, do_sample=False, max_length=12, mtp=False)
            assert len(gen_base) > 0
            assert all(0 <= token < cfg.vocab_size for token in gen_base)
            if with_dflash and not quantized_dflash:
                for mode in muse.DFLASH_MODES:
                    assert clip.generate(tokens, do_sample=False, max_length=12, mtp=mode) == gen_base
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_chunked_prefill_and_left_padding_with_mixed_ring_and_global_kv():
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=8, seed=19)
            ids = torch.arange(23)[None] % cfg.vocab_size
            pad_mask = torch.ones_like(ids)
            pad_mask[:, :2] = 0
            padded_out, _ = model(ids, attention_mask=pad_mask)
            assert torch.isfinite(padded_out).all()

            full_logits = _all_logits(model, model(ids)[0])
            cache = model.init_kv_cache(1, 32, "cpu", torch.float32)
            chunks = []
            for start, end in ((0, 6), (6, 11), (11, 23)):
                h, _, cache = model(ids[:, start:end], past_key_values=cache)
                chunks.append(_all_logits(model, h))
            assert (torch.cat(chunks, dim=1) - full_logits).abs().max().item() < 1e-5
            assert all(kv.index == 23 for kv in cache)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_masked_single_token_decode_matches_unmasked_before_and_after_ring_wrap():
    """P0 regression: speculative ring with capacity > sliding_window must gather chronological window whenever past+1 > window."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=8, seed=314)
            ids = torch.arange(30)[None] % cfg.vocab_size
            # capacity = 8 + 16 = 24: positions 8..23 exceed sliding_window=8 BEFORE physical wrap at 24; 24..29 are AFTER wrap.
            cache_unmasked = model.init_kv_cache(1, 32, "cpu", torch.float32, ring_extra=16)
            cache_masked = model.init_kv_cache(1, 32, "cpu", torch.float32, ring_extra=16)
            _, _, cache_unmasked = model(ids[:, :10], past_key_values=cache_unmasked)
            _, _, cache_masked = model(ids[:, :10], past_key_values=cache_masked)
            for pos in range(10, 28):
                tok = ids[:, pos:pos + 1]
                ones_mask = torch.ones((1, pos + 1), dtype=torch.long)
                h_u, _, cache_unmasked = model(tok, past_key_values=cache_unmasked)
                h_m, _, cache_masked = model(tok, attention_mask=ones_mask, past_key_values=cache_masked)
                assert (h_u - h_m).abs().max().item() < 1e-5, f"mismatch at pos={pos}"
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_resume_ordinary_state_with_dflash_persists_ring_extra_and_guards_headroom(monkeypatch, tmp_path):
    """P0 regression: ordinary generation persists ring_extra=0; resuming with DFlash works inside window and raises cleanly beyond window."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])
        with torch.inference_mode():
            # Case 1: exceeds sliding_window=8 -> explicit ValueError instead of tensor copy crash.
            target_small, _ = _mini_model(torch.float32, sliding_window=8, seed=77, with_dflash=True, dflash_window=16)
            embeds = target_small.get_input_embeddings()(torch.arange(6)[None]).float()
            path = str(tmp_path / "ord_small.safetensors")
            state = comfy.model_state.ModelState.open(path)
            target_small.generate(embeds.clone(), max_length=4, mtp=False, do_sample=False, execution_dtype=torch.float32, model_state=state)
            assert state.metadata["ring_extra"] == 0
            state.flush()
            state.save(path)

            saved = comfy.model_state.ModelState.open(path, create="never")
            pending = target_small.model.embed_tokens(torch.tensor([saved.metadata["pending"]]))
            with pytest.raises(ValueError, match="speculative ring headroom"):
                target_small.generate(
                    pending, max_length=6, mtp="dflash8", do_sample=False, execution_dtype=torch.float32,
                    model_state=saved, position_ids=torch.tensor([[saved.metadata["position"]]]),
                )
            # Legacy state missing ring_extra key must also default safely to 0.
            saved.metadata.pop("ring_extra", None)
            with pytest.raises(ValueError, match="speculative ring headroom"):
                target_small.generate(
                    pending, max_length=6, mtp="dflash8", do_sample=False, execution_dtype=torch.float32,
                    model_state=saved, position_ids=torch.tensor([[saved.metadata["position"]]]),
                )
            saved.release()

            # Case 2: stays within sliding_window=32 -> ordinary -> DFlash resume succeeds and matches uninterrupted generation.
            target_wide, _ = _mini_model(torch.float32, sliding_window=32, seed=78, with_dflash=True, dflash_window=32)
            embeds_w = target_wide.get_input_embeddings()(torch.arange(4)[None]).float()
            expected = target_wide.generate(embeds_w.clone(), max_length=10, mtp=False, do_sample=False, execution_dtype=torch.float32)
            path2 = str(tmp_path / "ord_wide.safetensors")
            state2 = comfy.model_state.ModelState.open(path2)
            first = target_wide.generate(embeds_w.clone(), max_length=4, mtp=False, do_sample=False, execution_dtype=torch.float32, model_state=state2)
            assert state2.metadata["ring_extra"] == 0
            state2.flush()
            state2.save(path2)

            saved2 = comfy.model_state.ModelState.open(path2, create="never")
            pending2 = target_wide.model.embed_tokens(torch.tensor([saved2.metadata["pending"]]))
            rest = target_wide.generate(
                pending2, max_length=6, mtp="dflash8", do_sample=False, execution_dtype=torch.float32,
                model_state=saved2, position_ids=torch.tensor([[saved2.metadata["position"]]]),
            )
            saved2.release()
            assert first + rest == expected
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_muse_norm_reflects_copy_to_param_weight_patches():
    """P1 regression: MuseNorm must not serve stale cached weights after comfy.utils.copy_to_param()."""
    with torch.inference_mode():
        norm = muse.MuseNorm(32, eps=1e-5, centered=True, device="cpu", dtype=torch.float32)
        norm.weight.fill_(0.1)
        x = torch.randn(1, 4, 32)
        out_before = norm(x)

        new_w = torch.full((32,), 0.75)
        comfy.utils.copy_to_param(norm, "weight", new_w)
        out_after = norm(x)
        expected = muse.rms_norm(x.float(), new_w.float() + 1.0, 1e-5).to(x.dtype)
        assert (out_after - expected).abs().max().item() < 1e-6
        assert (out_after - out_before).abs().max().item() > 0.1


def test_bf16_drafter_honors_fp32_compute_policy_without_crashing(monkeypatch):
    """BF16 drafter runs natively under FP32 execution (no target-only fallback) with exact greedy parity."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            target, _ = _mini_model(torch.bfloat16, sliding_window=8, seed=606, with_dflash=True, dflash_window=16)
            embeds = target.get_input_embeddings()(torch.arange(5)[None]).float()
            expected = target.generate(embeds.clone(), max_length=10, do_sample=False, execution_dtype=torch.float32, mtp=False)

            draft_calls = 0
            orig_fwd = target.dflash.forward

            def spy_fwd(*args, **kwargs):
                nonlocal draft_calls
                draft_calls += 1
                return orig_fwd(*args, **kwargs)

            monkeypatch.setattr(target.dflash, "forward", spy_fwd)
            assert target.generate(embeds.clone(), max_length=10, do_sample=False, mtp="dflash8") == expected
            assert draft_calls > 0
            draft_calls = 0
            assert target.generate(embeds.clone(), max_length=10, do_sample=False, execution_dtype=torch.float32, mtp="dflash8") == expected
            assert draft_calls > 0
            # Also verify BF16 drafter works in FP32 tree mode.
            assert target.generate(embeds.clone(), max_length=10, do_sample=False, execution_dtype=torch.float32, mtp="dflash_tree") == expected
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("mode", [False, "dflash8"])
def test_saved_state_preserves_and_merges_prompt_penalty_history(monkeypatch, tmp_path, mode):
    """P1 regression: initial_tokens and newly supplied turn prompt tokens must persist across ModelState resume."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=909, with_dflash=True, dflash_window=16)
            prompt_ids = [1, 2, 3, 4, 5, 6]
            embeds = target.get_input_embeddings()(torch.tensor([prompt_ids])).float()
            settings = dict(do_sample=False, execution_dtype=torch.float32, repetition_penalty=1.4, presence_penalty=0.8)
            expected = target.generate(embeds.clone(), max_length=12, mtp=False, initial_tokens=prompt_ids, **settings)

            path = str(tmp_path / f"pen_{mode}.safetensors")
            state = comfy.model_state.ModelState.open(path)
            first = target.generate(embeds.clone(), max_length=4, mtp=mode, initial_tokens=prompt_ids, model_state=state, **settings)
            assert set(prompt_ids).issubset(set(state.metadata["penalty_tokens"]))
            state.flush()
            state.save(path)

            saved = comfy.model_state.ModelState.open(path, create="never")
            pending = target.model.embed_tokens(torch.tensor([saved.metadata["pending"]]))
            rest = target.generate(
                pending, max_length=8, mtp=mode, initial_tokens=saved.metadata["pending"],
                model_state=saved, position_ids=torch.tensor([[saved.metadata["position"]]]), **settings,
            )
            assert first + rest == expected

            # Newly supplied Turn-2 prompt tokens must also be merged into penalty history.
            extra_tok = [cfg.vocab_size - 5]
            extra_emb = target.model.embed_tokens(torch.tensor([saved.metadata["pending"] + extra_tok]))
            pos_start = saved.metadata["position"]
            target.generate(
                extra_emb, max_length=2, mtp=mode, initial_tokens=saved.metadata["pending"] + extra_tok,
                model_state=saved, position_ids=torch.arange(pos_start, pos_start + 2).unsqueeze(0), **settings,
            )
            assert extra_tok[0] in saved.metadata["penalty_tokens"]
            assert set(prompt_ids).issubset(set(saved.metadata["penalty_tokens"]))
            saved.release()
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_batched_dflash_penalties_do_not_contaminate_first_sequence():
    """P1 regression: batch > 1 with DFlash must route safely through target-only path without cross-row penalty contamination."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=411, with_dflash=True, dflash_window=16)
            emb0 = target.get_input_embeddings()(torch.tensor([[1, 2, 3, 4]])).float()
            emb1 = target.get_input_embeddings()(torch.tensor([[20, 21, 22, 23]])).float()
            settings = dict(do_sample=False, execution_dtype=torch.float32, repetition_penalty=1.5, presence_penalty=0.7)
            single = target.generate(emb0.clone(), max_length=10, mtp=False, **settings)
            batched = target.generate(torch.cat([emb0, emb1], dim=0), max_length=10, mtp="dflash8", **settings)
            assert batched == single
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_embedded_tokenizer_clears_truncation_and_padding():
    """P1 regression: serialized tokenizer truncation/padding settings must not silently drop prompt tokens."""
    tok = Tokenizer(models.WordLevel({"[UNK]": 0, "one": 1, "two": 2, "three": 3, "four": 4, "<|eot|>": 5}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.enable_truncation(max_length=2)
    tok.enable_padding(length=6, pad_id=0, pad_token="[UNK]")
    raw_bytes = tok.to_str().encode("utf-8")

    wrapped = muse._MuseTokenizer.from_pretrained(raw_bytes)
    assert wrapped("one two three four")["input_ids"] == [1, 2, 3, 4]


def test_chunked_long_prefill_and_small_input_attention_flag(monkeypatch):
    """P1 regression: long prefill chunks cleanly (including 1-token tail) and sets small_input=False for seq_len > SPEC_ROWS."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=512, with_dflash=True, dflash_window=16)
            embeds = target.get_input_embeddings()(torch.arange(25)[None] % cfg.vocab_size).float()
            expected_base = target.generate(embeds.clone(), max_length=10, do_sample=False, execution_dtype=torch.float32, mtp=False)

            seen_small = []
            orig_opt = muse.optimized_attention_for_device

            def spy_opt(device, mask=False, small_input=False):
                seen_small.append(small_input)
                return orig_opt(device, mask=mask, small_input=small_input)

            monkeypatch.setattr(muse, "optimized_attention_for_device", spy_opt)
            # Single-shot prefill of 25 > SPEC_ROWS must request small_input=False.
            target.generate(embeds.clone(), max_length=2, do_sample=False, execution_dtype=torch.float32, mtp=False)
            assert False in seen_small
            assert True in seen_small

            # Chunked prefill (chunk=8 on 25 tokens -> 8, 8, 8, 1) must match unchunked generation across all modes.
            monkeypatch.setattr(muse, "PREFILL_CHUNK_SIZE", 8)
            assert target.generate(embeds.clone(), max_length=10, do_sample=False, execution_dtype=torch.float32, mtp=False) == expected_base
            for mode in muse.DFLASH_MODES:
                assert target.generate(embeds.clone(), max_length=10, do_sample=False, execution_dtype=torch.float32, mtp=mode) == expected_base
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.fixture
def kitchen_spec_attention(request, monkeypatch):
    """Optionally route speculative verify attention through comfy-kitchen GQA decode + tree merge
    (torch reference kernels on CPU) and count the calls."""
    calls = {"gqa": 0, "merge": 0, "enabled": bool(getattr(request, "param", False))}
    if getattr(request, "param", False):
        import comfy_kitchen
        gqa, merge = comfy_kitchen.flash_attention_decode_gqa, comfy_kitchen.flash_attention_decode_tree_merge

        def counted_gqa(*args, **kwargs):
            calls["gqa"] += 1
            return gqa(*args, **kwargs)

        def counted_merge(*args, **kwargs):
            calls["merge"] += 1
            return merge(*args, **kwargs)

        monkeypatch.setattr(muse.MuseGlimmerAttention, "_kitchen_ready", lambda self, x: True)
        monkeypatch.setattr(comfy_kitchen, "flash_attention_decode_gqa", counted_gqa)
        monkeypatch.setattr(comfy_kitchen, "flash_attention_decode_tree_merge", counted_merge)
    return calls


@pytest.mark.parametrize("kitchen_spec_attention", [False, True], indirect=True)
@pytest.mark.parametrize("sliding_window,prefill_len", [
    (64, 5),   # unwrapped MuseRingKV
    (8, 10),   # already wrapped MuseRingKV
    (8, 5),    # wraps mid-generation across tree compactions
])
@pytest.mark.parametrize("branch_case", ["off_chain_deep", "root_alt_branch", "mid_tree_diverge"])
def test_dflash_tree_multi_branch_exact_parity_and_compaction(kitchen_spec_attention, sliding_window, prefill_len, branch_case):
    """Multi-branch tree verify commits ONLY the accepted non-chain root-to-leaf path,
    compacts KV slots accurately across wrapped/unwrapped MuseRingKV, and matches mtp=False."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=sliding_window, seed=707)
            ids = (torch.arange(prefill_len)[None] * 5 + 2) % cfg.vocab_size
            embeds = model.get_input_embeddings()(ids).float()
            settings = dict(do_sample=False, repetition_penalty=1.18, presence_penalty=0.3, execution_dtype=torch.float32)
            expected = model.generate(embeds.clone(), max_length=26, mtp=False, **settings)

            def wrong(tok):
                return (tok + 1) % cfg.vocab_size

            class ControlledTreeDraft:
                window = 16
                mask_token_id = cfg.vocab_size - 1
                target_layers = [1, 3]

                def init_cache(self, batch, device, dtype, block_size):
                    return []

                def forward_tree(self, x, context, pos, context_length, cache, head, anchor, enable_graph,
                                 graph_owners=None, branch_factor=2, max_nodes=None):
                    # Tree layout (8 nodes, parent[r] < r):
                    #   0 (root) -> 1 (d1) -> 3 (d2) -> 5 (d3)
                    #            -> 2 (d1) -> 4 (d2) -> 6 (d3) -> 7 (d4)
                    parent = [-1, 0, 0, 1, 2, 3, 4, 6]
                    start = pos - prefill_len + 1
                    e = expected[start:start + 6] + [0] * 6
                    toks = [0] * 7
                    if branch_case == "root_alt_branch":
                        # Primary child 1 is wrong; alternate branch 2->4->6->7 holds exact tokens!
                        toks[0] = wrong(e[0])
                        toks[1] = e[0]
                        toks[2] = wrong(e[1])
                        toks[3] = e[1]
                        toks[4] = wrong(e[2])
                        toks[5] = e[2]
                        toks[6] = e[3]
                    elif branch_case == "mid_tree_diverge":
                        # Branch 2->4 matches depth 1..2, then diverges at depth 3 (node 6 wrong).
                        toks[0] = wrong(e[0])
                        toks[1] = e[0]
                        toks[2] = wrong(e[1])
                        toks[3] = e[1]
                        toks[4] = wrong(e[2])
                        toks[5] = wrong(e[2])
                        toks[6] = e[3]
                    else:
                        # off_chain_deep: chain 1 matches e[0], sibling 3 wrong, alternate 2->4->6 matches differently.
                        # Add a split at depth 2 off node 1: 0->1->3 (wrong), 0->1->4 (right)->6 (right)
                        parent = [-1, 0, 0, 1, 1, 3, 4, 6]
                        toks[0] = e[0]
                        toks[1] = wrong(e[0])
                        toks[2] = wrong(e[1])
                        toks[3] = e[1]
                        toks[4] = wrong(e[2])
                        toks[5] = e[2]
                        toks[6] = wrong(e[3])
                    return torch.tensor([toks], device=x.device, dtype=torch.long), parent

            model.dflash = ControlledTreeDraft()
            actual = model.generate(embeds.clone(), max_length=26, mtp="dflash_tree", **settings)
            assert actual == expected
            if kitchen_spec_attention["enabled"]:
                assert kitchen_spec_attention["gqa"] > 0 and kitchen_spec_attention["merge"] > 0
            # Stop-token truncation after non-chain commit must also match exactly.
            stop = expected[10]
            assert model.generate(embeds.clone(), max_length=26, stop_tokens=[stop], mtp="dflash_tree", **settings) == expected[:expected.index(stop) + 1]
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("kitchen_spec_attention", [True], indirect=True)
@pytest.mark.parametrize("sliding_window", [64, 8])
@pytest.mark.parametrize("mode", ["dflash8", "dflash16", "dflash_tree", "dflash_tree24", "dflash_tree32"])
def test_kitchen_gqa_spec_attention_exact_parity_global_and_unwrapped_ring(kitchen_spec_attention, sliding_window, mode):
    """Verify attention through comfy-kitchen flash_attention_decode_gqa (+ tree merge for trees) keeps
    bit-exact greedy parity on global layers and on ring layers while the window is unwrapped."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=sliding_window, seed=2718, with_dflash=True, dflash_window=16)
            embeds = model.get_input_embeddings()(torch.arange(5)[None] * 3 % cfg.vocab_size).float()
            settings = dict(do_sample=False, max_length=30, execution_dtype=torch.float32, repetition_penalty=1.1, presence_penalty=0.2)
            expected = model.generate(embeds.clone(), mtp=False, **settings)
            assert kitchen_spec_attention["gqa"] == 0
            assert model.generate(embeds.clone(), mtp=mode, **settings) == expected
            assert kitchen_spec_attention["gqa"] > 0
            assert (kitchen_spec_attention["merge"] > 0) == mode.startswith("dflash_tree")
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_draft_tree_mask_i32_wraps_row_31_sign_bit():
    from comfy.text_encoders.dflash import DraftTree
    tree = DraftTree(list(range(-1, 31)), "cpu")
    assert tree.mask.dtype == torch.int64 and tree.mask_i32.dtype == torch.int32
    assert tree.mask_i32[31].item() == -1  # all 32 bits set
    assert (tree.mask_i32.to(torch.int64) & 0xFFFFFFFF).tolist() == tree.mask.tolist()
    small = DraftTree(list(range(-1, 7)), "cpu")
    assert torch.equal(small.mask_i32, small.mask)


@pytest.mark.parametrize("sliding_window", [64, 8])
@pytest.mark.parametrize("sampled", [False, True])
def test_real_dflash_tree_exact_parity_and_streaming(monkeypatch, sliding_window, sampled):
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        def draw(weights, num_samples, generator=None):
            return ((weights.cumsum(-1) / weights.sum(-1, keepdim=True)) < 0.73).sum(-1, keepdim=True)

        monkeypatch.setattr(torch, "multinomial", draw)
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=sliding_window, seed=515, with_dflash=True, dflash_window=16)
            embeds = model.get_input_embeddings()(torch.arange(10)[None] % cfg.vocab_size).float()
            settings = dict(
                do_sample=sampled, max_length=28, execution_dtype=torch.float32,
                repetition_penalty=1.2, presence_penalty=0.4,
                temperature=0.7, top_k=7, top_p=0.95, min_p=0.05,
            )
            expected = model.generate(embeds.clone(), mtp=False, **settings)
            prefixes = []
            with stream_generated_tokens(lambda ids: prefixes.append(ids.copy())):
                actual = model.generate(embeds.clone(), mtp="dflash_tree", dflash_tree_branch_factor=2, **settings)
            assert actual == expected
            assert prefixes[-1] == expected
            assert all(ids == expected[:len(ids)] for ids in prefixes)
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_suffix_copy_lookup_hits_rollback_and_draft_cache_consistency():
    """Suffix lookup skips the drafter on hits, rolls back mismatches losslessly, and preserves
    exact DFlash2 ring cache positions when drafter calls resume."""
    from comfy.text_encoders.suffix_draft import SuffixLookupIndex

    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=812, with_dflash=True, dflash_window=16)
            prompt_ids = [3, 7, 11, 13, 17, 19, 23, 29]
            embeds = target.get_input_embeddings()(torch.tensor([prompt_ids])).float()
            settings = dict(do_sample=False, execution_dtype=torch.float32, repetition_penalty=1.1, presence_penalty=0.2)
            expected = target.generate(embeds.clone(), max_length=24, mtp=False, initial_tokens=prompt_ids, **settings)

            # Seed suffix index with a long match matching the start of expected (triggers full copy hit)
            # AND a second case with a mismatched continuation (triggers rollback + drafter resume).
            sep = cfg.vocab_size - 1
            suffix_idx = SuffixLookupIndex(min_match=4)
            # Construct history ending in prompt_ids[-3:] + [expected[0]] followed by exact expected[1:8].
            anchor_seq = prompt_ids[-3:] + [expected[0]]
            suffix_idx.extend(anchor_seq + expected[1:8] + [sep] + anchor_seq)

            draft_calls_with_suffix = []
            orig_fwd = target.dflash.forward

            def spy_fwd(x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None):
                draft_calls_with_suffix.append((pos, context_length))
                return orig_fwd(x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners)

            target.dflash.forward = spy_fwd
            actual = target.generate(
                embeds.clone(), max_length=24, mtp="dflash8", initial_tokens=prompt_ids,
                suffix_draft=suffix_idx, **settings,
            )
            assert actual == expected
            assert suffix_idx.hits >= 1
            # First step skipped drafter, so the first drafter call sees accumulated context_length > 1.
            assert draft_calls_with_suffix[0][1] > 1

            # Now test mismatch rollback: suffix predicts wrong tokens after matching anchor.
            bad_suffix = SuffixLookupIndex(min_match=4)
            bad_cont = [(t + 1) % cfg.vocab_size for t in expected[1:6]]
            bad_suffix.extend(anchor_seq + bad_cont + [sep] + anchor_seq)
            actual_bad = target.generate(
                embeds.clone(), max_length=24, mtp="dflash8", initial_tokens=prompt_ids,
                suffix_draft=bad_suffix, **settings,
            )
            assert actual_bad == expected
            assert bad_suffix.hits >= 1

            # Also verify suffix_draft works seamlessly with dflash_tree (explicit suffix_min_draft_len=1) and wrapped RingKV.
            tree_suffix = SuffixLookupIndex(min_match=4)
            tree_suffix.extend(anchor_seq + expected[1:5] + [sep] + anchor_seq)
            actual_tree = target.generate(
                embeds.clone(), max_length=24, mtp="dflash_tree", initial_tokens=prompt_ids,
                suffix_draft=tree_suffix, suffix_min_draft_len=1, **settings,
            )
            assert actual_tree == expected
            assert tree_suffix.hits >= 1

            # Verify default suffix_min_draft_len gating skips tiny 4-token hits under dflash16 (default min_draft=8).
            # History has exactly 4 continuation tokens strictly before the end (cont_start=4, n=8).
            short_suffix = SuffixLookupIndex(min_match=4)
            short_suffix.extend(anchor_seq + anchor_seq)
            actual_gated = target.generate(
                embeds.clone(), max_length=24, mtp="dflash16", initial_tokens=prompt_ids,
                suffix_draft=short_suffix, **settings,
            )
            assert actual_gated == expected
            assert short_suffix.hits == 0

            # Verify graph-resident padded suffix: partial match (valid_len=5 < rows-1=7) stays at full width=8
            # with decode_buffers attached.
            verify_shapes = []
            orig_model_fwd = target.model.forward

            def spy_model_fwd(*args, **kwargs):
                emb = kwargs.get("embeds")
                freqs = kwargs.get("freqs_cis")
                pkv = kwargs.get("past_key_values")
                if emb is not None and pkv is not None and pkv[0].index > 0 and emb.shape[1] > 1:
                    verify_shapes.append((emb.shape[1], freqs.shape[2] if freqs is not None else None, kwargs.get("decode_buffers") is not None))
                return orig_model_fwd(*args, **kwargs)

            target.model.forward = spy_model_fwd
            padded_suffix = SuffixLookupIndex(min_match=4)
            # Exact valid_len=5 (< max_draft=7 for dflash8): cont_start=4, n=9.
            padded_suffix.extend(anchor_seq + expected[1:2] + anchor_seq)
            actual_padded = target.generate(
                embeds.clone(), max_length=24, mtp="dflash8", initial_tokens=prompt_ids,
                suffix_draft=padded_suffix, **settings,
            )
            assert actual_padded == expected
            assert padded_suffix.hits >= 1
            assert verify_shapes[0] == (8, 8, True)
            assert padded_suffix.tokens_drafted == 5
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("mode,target_rows", [
    ("dflash_tree24", 24),
    ("dflash_tree32", 32),
])
@pytest.mark.parametrize("sliding_window,prefill_len", [
    (64, 5),   # unwrapped MuseRingKV
    (8, 10),   # wrapped MuseRingKV across sliding-window boundary
])
def test_dflash_tree24_and_tree32_full_trunk_and_wrapped_ring_kv(mode, target_rows, sliding_window, prefill_len):
    """dflash_tree24/32 preserve the full 16-node primary trunk while verifying 24/32 nodes
    with exact greedy parity across both unwrapped and wrapped MuseRingKV."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            # 1. Real DFlash2 (block_size=16) emitting full 24/32-node trees.
            model, cfg = _mini_model(torch.float32, sliding_window=sliding_window, seed=1024, with_dflash=True, dflash_window=16)
            ids = (torch.arange(prefill_len)[None] * 3 + 1) % cfg.vocab_size
            embeds = model.get_input_embeddings()(ids).float()
            settings = dict(do_sample=False, repetition_penalty=1.15, presence_penalty=0.25, execution_dtype=torch.float32)
            expected = model.generate(embeds.clone(), max_length=28, mtp=False, **settings)

            seen_tree_sizes = []
            orig_ft = model.dflash.forward_tree

            def spy_ft(*args, **kwargs):
                toks, parent = orig_ft(*args, **kwargs)
                seen_tree_sizes.append((len(parent), parent[:16]))
                assert kwargs.get("max_nodes") == target_rows
                assert args[0].shape[1] == 16  # drafter always runs 16-row block
                return toks, parent

            model.dflash.forward_tree = spy_ft
            actual = model.generate(embeds.clone(), max_length=28, mtp=mode, **settings)
            assert actual == expected
            assert seen_tree_sizes
            assert all(n == target_rows and trunk == list(range(-1, 15)) for n, trunk in seen_tree_sizes)

            # 2. Controlled off-chain branch win at index >= 16 (including bit 31 for tree32!).
            def wrong(tok):
                return (tok + 1) % cfg.vocab_size

            class ControlledWideTree:
                window = 16
                mask_token_id = cfg.vocab_size - 1
                target_layers = [1, 3]

                def init_cache(self, batch, device, dtype, block_size):
                    return []

                def forward_tree(self, x, context, pos, context_length, cache, head, anchor, enable_graph,
                                 graph_owners=None, branch_factor=2, max_nodes=None):
                    n = target_rows
                    start = pos - prefill_len + 1
                    e = expected[start:start + 16] + [0] * 16
                    # Nodes 0..15: full primary trunk. Nodes 16..n-1: alternates off trunk nodes.
                    parent = list(range(-1, 15))
                    toks = [wrong(e[0])] + [wrong(e[i]) for i in range(1, 15)]
                    for r in range(16, n):
                        parent.append(0 if r == n - 1 else (r - 16) % 15)
                        toks.append(wrong(e[0]))
                    # Place exact match on the VERY LAST alternate node (index 23 or 31!).
                    if pos % 2 == 0:
                        toks[n - 2] = e[0]  # node n-1 is a child of root 0
                    else:
                        # Deep on-chain match of length 15 on primary trunk.
                        for d in range(15):
                            toks[d] = e[d]
                    return torch.tensor([toks], device=x.device, dtype=torch.long), parent

            ctrl_model, _ = _mini_model(torch.float32, sliding_window=sliding_window, seed=1024, with_dflash=False)
            ctrl_model.dflash = ControlledWideTree()
            actual_ctrl = ctrl_model.generate(embeds.clone(), max_length=28, mtp=mode, **settings)
            assert actual_ctrl == expected
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


def test_ema_break_even_governor_bypass_probe_and_exact_parity():
    """EMA governor bypasses low-acceptance stretches, probes periodically, recovers when
    acceptance rises, and preserves 100% bit-exact greedy parity throughout."""
    from comfy.text_encoders.suffix_draft import BreakEvenGovernor

    gov = BreakEvenGovernor(alpha=0.5, min_tau=1.5, warmup=3, probe_interval=4)
    assert gov.should_draft()
    for _ in range(3):
        gov.record_draft_step(1)
    assert gov.bypassing
    assert gov.ema_tau == pytest.approx(1.0)
    assert not gov.should_draft()
    for _ in range(3):
        gov.record_bypass_step()
        assert not gov.should_draft()
    gov.record_bypass_step()
    assert gov.should_draft()  # probe step after probe_interval=4 bypass steps
    gov.record_draft_step(4)
    assert not gov.bypassing
    assert gov.ema_tau > 1.5

    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            target, cfg = _mini_model(torch.float32, sliding_window=8, seed=913)
            embeds = target.get_input_embeddings()(torch.arange(6)[None]).float()
            expected = target.generate(embeds.clone(), max_length=24, do_sample=False, execution_dtype=torch.float32, mtp=False)

            calls = 0

            class AlwaysRejectDraft:
                window = 16
                mask_token_id = 0
                target_layers = [1, 3]

                def init_cache(self, batch, device, dtype, block_size):
                    return []

                def __call__(self, x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None):
                    nonlocal calls
                    calls += 1
                    idx = pos - embeds.shape[1] + 1
                    bad = (expected[idx] + 1) % cfg.vocab_size
                    return torch.full((1, x.shape[1] - 1), bad, device=x.device, dtype=torch.long)

            target.dflash = AlwaysRejectDraft()
            live_gov = BreakEvenGovernor(alpha=0.5, min_tau=1.5, warmup=3, probe_interval=4)
            actual = target.generate(
                embeds.clone(), max_length=24, do_sample=False, execution_dtype=torch.float32,
                mtp="dflash8", ema_governor=live_gov,
            )
            assert actual == expected
            assert live_gov.bypass_steps > 0
            assert calls < 23  # bypassed most low-acceptance turns instead of drafting every step
            assert live_gov.draft_steps == calls
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_eager_rms_norm_centered_input_act_matches_muse_norm(dtype):
    norm = muse.MuseNorm(64, 1e-5, centered=True, device="cpu", dtype=dtype)
    with torch.no_grad():
        norm.weight.uniform_(-0.15, 0.15)
        x = torch.randn(2, 5, 64, dtype=dtype)
        assert norm.input_act == "rms_norm_centered"
        assert muse.MuseNorm(64, 1e-5, device="cpu", dtype=dtype).input_act == "rms_norm"
        assert norm.scale() is norm.weight
        assert torch.equal(comfy.ops._eager_input_act(x, norm.input_act, norm.scale(), norm.eps), norm(x))


def test_centered_norm_folds_into_combined_linears_with_exact_parity(monkeypatch):
    """With a fused linear_input_act available, both pre-norms fold into the QKVG and gate/up
    linears (norm weight passed raw) and generation stays bit-exact, including DFlash verify."""
    prev_attn = comfy.model_management.ENABLE_PYTORCH_ATTENTION
    comfy.model_management.ENABLE_PYTORCH_ATTENTION = False
    try:
        with torch.inference_mode():
            model, cfg = _mini_model(torch.float32, sliding_window=8, seed=1717, with_dflash=True, dflash_window=16)
            embeds = model.get_input_embeddings()(torch.arange(6)[None]).float()
            settings = dict(do_sample=False, max_length=24, execution_dtype=torch.float32, repetition_penalty=1.1, presence_penalty=0.2)
            expected = model.generate(embeds.clone(), mtp=False, **settings)

            calls = []

            def fused(linear, x, input_act, act_weight=None, act_eps=0.0, residual=None, residual_scale=None):
                calls.append((isinstance(linear, comfy.ops.CombinedLinear), input_act))
                h = comfy.ops._eager_input_act(x, input_act, act_weight, act_eps)
                if isinstance(linear, comfy.ops.CombinedLinear):
                    return torch.cat([member(h) for member in linear.linears], dim=-1)
                return linear(h)

            monkeypatch.setattr(comfy.ops, "linear_input_act", fused)
            for mode in (False, "dflash8", "dflash_tree24"):
                calls.clear()
                assert model.generate(embeds.clone(), mtp=mode, **settings) == expected
                centered = [c for c in calls if c == (True, "rms_norm_centered")]
                assert len(centered) >= 2 * cfg.num_hidden_layers
    finally:
        comfy.model_management.ENABLE_PYTORCH_ATTENTION = prev_attn


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("sliding_window", [8, None])
def test_muse_attention_normalize_matches_reference_and_kitchen_rms_rope(dtype, sliding_window):
    import comfy_kitchen

    torch.manual_seed(77)
    cfg = _mini_config(sliding_window=8)
    idx = 0 if sliding_window is not None else 3
    attn = muse.MuseGlimmerAttention(cfg, index=idx, device="cpu", dtype=dtype, operations=comfy.ops.manual_cast)
    q = torch.randn(1, cfg.num_attention_heads, 5, cfg.head_dim, dtype=dtype)
    k = torch.randn(1, cfg.num_key_value_heads, 5, cfg.head_dim, dtype=dtype)
    pos = torch.arange(5).unsqueeze(0)
    freqs = llama.rope_matrix(llama.precompute_freqs_cis(cfg.head_dim, pos, cfg.rope_theta, device="cpu"))

    ref_q = muse.rms_norm(q, eps=cfg.rms_norm_eps) * cfg.qk_scale_factor
    ref_k = muse.rms_norm(k, eps=cfg.rms_norm_eps)
    if sliding_window is not None:
        ref_q, ref_k = llama.apply_rope(ref_q, ref_k, freqs)

    got_q, got_k = attn.normalize(q.clone(), k.clone(), freqs)
    # 1 BF16 ULP tolerance on magnitudes up to ~10 (exact fp32 q_scale avoids 3.87 -> 3.875 drift).
    tol = 1e-5 if dtype == torch.float32 else 0.065
    assert (got_q.float() - ref_q.float()).abs().max().item() < tol
    assert (got_k.float() - ref_k.float()).abs().max().item() < tol

    if sliding_window is not None:
        q_scale, k_scale = attn._get_qk_scales(q.device, torch.float32)
        assert q_scale.dtype == torch.float32 and k_scale.dtype == torch.float32
        # Ensure k_scale stays 1.0 (never accidentally scaled by qk_scale_factor).
        assert torch.all(k_scale == 1.0)
        assert torch.allclose(q_scale, torch.full_like(q_scale, cfg.qk_scale_factor), atol=1e-6)
        ck_q, ck_k = comfy_kitchen.rms_rope_split_half(q, k, freqs, q_scale, k_scale, epsilon=cfg.rms_norm_eps)
        assert (ck_q.float() - ref_q.float()).abs().max().item() < tol
        assert (ck_k.float() - ref_k.float()).abs().max().item() < tol
