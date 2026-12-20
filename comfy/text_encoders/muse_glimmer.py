"""Muse Glimmer text LM with bundled DFlash2 speculative decoding."""
import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from comfy import sd1_clip
import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.utils
import comfy_kitchen
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_for_device
from comfy.rmsnorm import rms_norm
from comfy.text_encoders.dflash import AsyncContextCommitter, DFlash, DraftTree, gqa_folded_attention
from comfy.text_encoders.gemma4 import RingKV
from comfy.text_encoders.suffix_draft import BreakEvenGovernor, SuffixLookupIndex
from comfy.text_encoders.llama import (
    MLP,
    SPEC_ROWS,
    BaseGenerate,
    BaseLlama,
    FixedKV,
    KVCacheModel,
    apply_penalty,
    apply_rope,
    generate_dtype,
    get_graph_owner,
    penalty_active,
    precompute_freqs_cis,
    rope_matrix,
)
from comfy.text_encoders.token_stream import report_generated_tokens
from comfy.text_encoders.tokenizer import FastTokenizer


TREE_MODES = ("dflash_tree", "dflash_tree24", "dflash_tree32")
DFLASH_MODES = ("dflash8", "dflash16", "dflash auto", *TREE_MODES)
# Muse-Glimmer is pure dense attention (zero GatedDeltaNet layers), so speculative verify
# width is not capped by comfy_kitchen.gated_delta_slot_max (which can be 8 on Ampere/3060).
MUSE_SPEC_ROWS = max(SPEC_ROWS, 32)
MAX_TREE_ROWS = MUSE_SPEC_ROWS
PREFILL_CHUNK_SIZE = 2048


@dataclass
class MuseGlimmerConfig:
    hidden_size: int = 6656
    intermediate_size: int = 19968
    vocab_size: int = 202048
    num_hidden_layers: int = 52
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    sliding_window: int = 2048
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    qk_scale_factor: float = 3.87
    rope_theta: float = 500000.0
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0
    max_position_embeddings: int = 1048576
    mlp_activation: str = "silu"
    stop_tokens: list = field(default_factory=lambda: [200001, 200008])


def _shared_kv_state(batch, device, pos_rows=None):
    position = torch.empty((SPEC_ROWS if pos_rows is None else pos_rows,), device=device, dtype=torch.int64)
    seqlen = torch.empty((batch,), device=device, dtype=torch.int32)
    last_written = torch.empty((1,), device=device, dtype=torch.int64)
    prefix_seqlen = torch.empty((batch,), device=device, dtype=torch.int32)
    return position, seqlen, last_written, {"step": None, "masks": {}, "slots": None, "tree": None, "prefix_seqlen": prefix_seqlen}


def _tree_step_key(tree):
    return (None, 0) if tree is None else (id(tree), getattr(tree, "version", 0))


@dataclass
class MuseFixedKV(FixedKV):
    """Global-attention fixed KV cache with CUDA-graphable M=1, M=8/16, and tree verify state."""
    last_written: torch.Tensor = None
    tracker: dict = None

    def restore_state(self, state):
        super().restore_state(state)
        self.tracker["step"] = None

    def rollback(self, discard=1):
        self.index -= discard
        self.tracker["step"] = None

    def commit_path(self, base, path):
        """Compact accepted tree rows ``path[1:]`` into contiguous slots ``base + 1 ..``."""
        cap = self.key.shape[2]
        for k, r in enumerate(path[1:], 1):
            if r != k:
                dst, src = (base + k) % cap, (base + r) % cap
                self.key[:, :, dst] = self.key[:, :, src]
                self.value[:, :, dst] = self.value[:, :, src]

    def can_write_in_place(self, seq_len):
        return self.index + seq_len <= self.key.shape[2]

    def _update_mask(self, seq, dtype):
        t = self.tracker
        cap = self.key.shape[2]
        device = self.position.device
        if t["slots"] is None or t["slots"].device != device or t["slots"].shape[0] != cap:
            with comfy.model_prefetch.pause_malloc_graph():
                t["slots"] = torch.arange(cap, device=device)
        mkey = (seq, dtype)
        buf = t["masks"].get(mkey)
        if buf is None or buf.device != device or buf.shape[-1] != cap:
            with comfy.model_prefetch.pause_malloc_graph():
                buf = torch.empty((1, 1, seq, cap), device=device, dtype=dtype)
                t["masks"][mkey] = buf
        last = self.last_written
        tree = t.get("tree")
        if tree is not None and seq > 1:
            base = last - (seq - 1)
            visible = t["slots"][None, :] < base
            tree_ok = torch.zeros((seq, cap), device=device, dtype=torch.bool)
            tree_ok.index_copy_(1, self.position[:seq], tree.ancestor_bool[:seq, :seq])
            visible = visible | tree_ok
        else:
            query_pos = last - torch.arange(seq - 1, -1, -1, device=device)
            visible = t["slots"][None, :] <= query_pos[:, None]
        buf.zero_().masked_fill_(~visible.view(1, 1, seq, cap), float("-inf"))

    def prepare(self, num_tokens, mask_dtype=None):
        t = self.tracker
        step_key = (self.index, num_tokens, mask_dtype, *_tree_step_key(t.get("tree")))
        if t["step"] == step_key:
            return
        t["step"] = step_key
        torch.arange(self.index, self.index + self.position.shape[0], out=self.position)
        self.seqlen.fill_(self.index + num_tokens)
        t["prefix_seqlen"].fill_(self.index)
        self.last_written.fill_(self.index + num_tokens - 1)
        if mask_dtype is not None:
            self._update_mask(num_tokens, mask_dtype)

    def write(self, xk, xv):
        slots = self.position[:xk.shape[2]]
        self.key.index_copy_(2, slots, xk)
        self.value.index_copy_(2, slots, xv)

    def get_mask(self, seq, dtype):
        return self.tracker["masks"][(seq, dtype)]


@dataclass
class MuseRingKV(RingKV):
    """Sliding-window ring KV cache with exact rollback & tree compaction across wrap-around.

    When allocated with capacity >= window + max_verify_tokens, writing up to
    max_verify_tokens speculative positions never overwrites any valid
    historical key in [past - window + 1 .. past - 1], so rolling back any
    rejected tail (or compacting an accepted tree path) preserves 100% exact KV state.
    """
    window: int = 0
    last_written: torch.Tensor = None
    tracker: dict = None

    def restore_state(self, state):
        super().restore_state(state)
        self.tracker["step"] = None

    def rollback(self, discard=1):
        self.index -= discard
        self.tracker["step"] = None

    def commit_path(self, base, path):
        """Compact accepted tree rows ``path[1:]`` into contiguous ring slots ``(base + k) % cap``."""
        cap = self.key.shape[2]
        for k, r in enumerate(path[1:], 1):
            if r != k:
                dst, src = (base + k) % cap, (base + r) % cap
                self.key[:, :, dst] = self.key[:, :, src]
                self.value[:, :, dst] = self.value[:, :, src]

    def can_write_in_place(self, seq_len):
        cap = self.key.shape[2]
        return seq_len <= cap and (self.index + seq_len <= cap or cap >= self.window + seq_len)

    def _update_mask(self, seq, dtype):
        t = self.tracker
        cap = self.key.shape[2]
        device = self.position.device
        if t["slots"] is None or t["slots"].device != device or t["slots"].shape[0] != cap:
            with comfy.model_prefetch.pause_malloc_graph():
                t["slots"] = torch.arange(cap, device=device)
        mkey = (seq, dtype)
        buf = t["masks"].get(mkey)
        if buf is None or buf.device != device or buf.shape[-1] != cap:
            with comfy.model_prefetch.pause_malloc_graph():
                buf = torch.empty((1, 1, seq, cap), device=device, dtype=dtype)
                t["masks"][mkey] = buf
        last = self.last_written
        slot_pos = last - (last - t["slots"]).remainder(cap)
        tree = t.get("tree")
        if tree is not None and seq > 1:
            base = last - (seq - 1)
            query_pos = base + tree.positions[0, :seq]
            prefix_ok = (
                (slot_pos[None, :] >= 0)
                & (slot_pos[None, :] < base)
                & (slot_pos[None, :] > query_pos[:, None] - self.window)
            )
            tree_in_win = tree.ancestor_bool[:seq, :seq] & (query_pos[None, :] > query_pos[:, None] - self.window)
            tree_ok = torch.zeros((seq, cap), device=device, dtype=torch.bool)
            tree_ok.index_copy_(1, self.position[:seq], tree_in_win)
            visible = prefix_ok | tree_ok
        else:
            query_pos = last - torch.arange(seq - 1, -1, -1, device=device)
            visible = (
                (slot_pos[None, :] >= 0)
                & (slot_pos[None, :] <= query_pos[:, None])
                & (slot_pos[None, :] > query_pos[:, None] - self.window)
            )
        buf.zero_().masked_fill_(~visible.view(1, 1, seq, cap), float("-inf"))

    def prepare(self, num_tokens, mask_dtype=None):
        t = self.tracker
        step_key = (self.index, num_tokens, mask_dtype, *_tree_step_key(t.get("tree")))
        if t["step"] == step_key:
            return
        t["step"] = step_key
        cap = self.key.shape[2]
        torch.arange(self.index, self.index + self.position.shape[0], out=self.position)
        self.position.remainder_(cap)
        self.seqlen.fill_(min(self.index + num_tokens, cap))
        t["prefix_seqlen"].fill_(min(self.index, cap))
        self.last_written.fill_(self.index + num_tokens - 1)
        if mask_dtype is not None:
            self._update_mask(num_tokens, mask_dtype)

    def write(self, xk, xv):
        slots = self.position[:xk.shape[2]]
        self.key.index_copy_(2, slots, xk)
        self.value.index_copy_(2, slots, xv)

    def get_mask(self, seq, dtype):
        return self.tracker["masks"][(seq, dtype)]


class MuseNorm(nn.Module):
    def __init__(self, size, eps, centered=False, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, device=device, dtype=dtype))
        self.eps = eps
        self.centered = centered

    @property
    def input_act(self):
        return "rms_norm_centered" if self.centered else "rms_norm"

    def scale(self):
        # Raw checkpoint weight: the centered fused quantizer adds 1.0 in FP32, with no BF16 rounding.
        return self.weight

    def forward(self, x):
        if not self.centered:
            w = self.weight
            if w.device != x.device or w.dtype != x.dtype:
                w = comfy.model_management.cast_to(w, dtype=x.dtype, device=x.device)
            return rms_norm(x, w, self.eps)
        if x.device.type == "cuda" and hasattr(comfy_kitchen, "rms_norm_centered"):
            w = self.weight if self.weight.device == x.device else comfy.model_management.cast_to(self.weight, dtype=self.weight.dtype, device=x.device)
            return comfy_kitchen.rms_norm_centered(x, w, self.eps, add_one=True)
        # Centered RMSNorm (1 + w) keeps FP32 scale to preserve BF16 precision near 1.0.
        w_eff = comfy.model_management.cast_to(self.weight, dtype=torch.float32, device=x.device) + 1.0
        if x.dtype == torch.float32:
            return rms_norm(x, w_eff, self.eps)
        return rms_norm(x.float(), w_eff, self.eps).to(x.dtype)


def _normed_embedding(ops, config, device, dtype):
    class NormedEmbedding(ops.Embedding):
        def forward(self, input_ids, out_dtype=None):
            x = super().forward(input_ids, out_dtype=out_dtype)
            return rms_norm(x, eps=config.rms_norm_eps)

        def host_rows(self, input_ids, out_dtype=None):
            x = super().host_rows(input_ids, out_dtype=out_dtype)
            return rms_norm(x, eps=config.rms_norm_eps)
    return NormedEmbedding(config.vocab_size, config.hidden_size, device=device, dtype=dtype)


class MuseGlimmerAttention(nn.Module):
    def __init__(self, config, index, device=None, dtype=None, operations=None):
        super().__init__()
        self.config = config
        self.sliding_window = config.sliding_window if index % 4 != 3 else None
        self.comfy_attention = ComfyAttention()
        inner = config.num_attention_heads * config.head_dim
        kv = config.num_key_value_heads * config.head_dim
        self.inner = inner
        self.kv = kv
        for name, n, k in (("q_proj", inner, config.hidden_size), ("k_proj", kv, config.hidden_size),
                           ("v_proj", kv, config.hidden_size), ("gate_proj", inner, config.hidden_size),
                           ("o_proj", config.hidden_size, inner)):
            setattr(self, name, operations.Linear(k, n, bias=False, device=device, dtype=dtype))
        self.combined_qkvg = comfy.ops.CombinedLinear((self.q_proj, self.k_proj, self.v_proj, self.gate_proj))
        self._qk_scales = {}

    def _get_qk_scales(self, device, dtype):
        key = (device, dtype)
        scales = self._qk_scales.get(key)
        if scales is None:
            with comfy.model_prefetch.pause_malloc_graph():
                # Keep FP32 q_scale so 3.87 doesn't round to 3.875 in BF16 (rms_rope_gqa supports fp32_weights=True).
                q_scale = torch.full((self.config.head_dim,), self.config.qk_scale_factor, device=device, dtype=torch.float32)
                k_scale = torch.ones((self.config.head_dim,), device=device, dtype=torch.float32)
            scales = (q_scale, k_scale)
            self._qk_scales[key] = scales
        return scales

    def project(self, x, norm=None):
        """QKV+gate projections of ``norm(x)``; ``norm`` folds into the combined linear's input quantizer."""
        c = self.config
        shape = (*x.shape[:2], -1, c.head_dim)
        if norm is not None:
            qkvg = comfy.ops.linear_input_act(self.combined_qkvg, x, norm.input_act, norm.scale(), norm.eps)
            if qkvg is NotImplemented:
                x = norm(x)
                qkvg = self.combined_qkvg.forward(x)
        else:
            qkvg = self.combined_qkvg.forward(x)
        if qkvg is not NotImplemented:
            q, k, v, gate = qkvg.split((self.inner, self.kv, self.kv, self.inner), dim=-1)
            return (q.view(shape).transpose(1, 2),
                    k.view(shape).transpose(1, 2),
                    v.view(shape).transpose(1, 2), gate)
        return (self.q_proj(x).view(shape).transpose(1, 2),
                self.k_proj(x).view(shape).transpose(1, 2),
                self.v_proj(x).view(shape).transpose(1, 2), self.gate_proj(x))

    def normalize(self, q, k, freqs_cis):
        q_scale, k_scale = self._get_qk_scales(q.device, torch.float32)
        if self.sliding_window is not None:
            if (q.device.type == "cuda" and q.dtype in (torch.bfloat16, torch.float16)
                    and hasattr(comfy_kitchen, "rms_rope_split_half")):
                matrix = rope_matrix(freqs_cis)
                if matrix.ndim == 5:
                    matrix = matrix.unsqueeze(0)
                return comfy_kitchen.rms_rope_split_half(
                    q, k, matrix, q_scale, k_scale, epsilon=self.config.rms_norm_eps,
                )
            q = rms_norm(q.float(), q_scale, self.config.rms_norm_eps).to(q.dtype) if q.dtype != torch.float32 else rms_norm(q, q_scale, self.config.rms_norm_eps)
            k = rms_norm(k, eps=self.config.rms_norm_eps)
            return apply_rope(q, k, freqs_cis)
        q = rms_norm(q.float(), q_scale, self.config.rms_norm_eps).to(q.dtype) if q.dtype != torch.float32 else rms_norm(q, q_scale, self.config.rms_norm_eps)
        k = rms_norm(k, eps=self.config.rms_norm_eps)
        return q, k

    def attend(self, q, k, v, mask):
        attention = optimized_attention_for_device(q.device, mask=mask is not None, small_input=q.shape[2] <= SPEC_ROWS)
        q, k, v = map(AttentionTensorContainer, (q, k, v))
        return attention(
            q, k, v, self.config.num_attention_heads, mask=mask, skip_reshape=True,
            scale=self.config.head_dim ** -0.5, enable_gqa=True, preferred_attention=self.comfy_attention)

    def _gqa_spec_attend(self, q, k, v, mask):
        """GQA head-folded verify attention: reads K/V once per KV head instead of groupsx.

        Avoids CUTLASS fmha_sm80 launching with zero split-KV and 16x redundant K/V reads
        for small speculative query widths over a dense additive float mask, while keeping
        static tensor shapes (100% CUDA-graphable) across FixedKV, wrapped RingKV, and trees.
        """
        return gqa_folded_attention(q, k, v, mask)

    def _kitchen_ready(self, x):
        """Native head_dim-128 GQA decode + 32-row tree merge (comfy-kitchen with ``causal_tree_mask``)."""
        if x.device.type != "cuda" or x.dtype != torch.bfloat16 or self.comfy_attention.method is not None:
            return False
        if self.config.head_dim not in (128, 256):
            return False
        if getattr(getattr(comfy_kitchen, "flash_attention", None), "causal_tree_mask", None) is None:
            return False
        return comfy_kitchen.flash_attention_decode_gqa_is_available(x.device, x.dtype)

    def _kitchen_spec_ok(self, x, cache, length, enable_graph):
        """Whether speculative verify attention can run on comfy-kitchen GQA decode (no dense mask).

        Global layers always can. Sliding-window ring layers only while the whole sequence still
        fits inside the window (the kernel has no window/ring support) and outside CUDA graphs,
        where this choice would otherwise be baked into the captured graph.
        """
        if length > 32 or not self._kitchen_ready(x):
            return False
        if self.sliding_window is None:
            return True
        return not enable_graph and cache.index + length <= self.sliding_window

    def _kitchen_spec_attend(self, q, k, v, cache):
        tree = cache.tracker.get("tree")
        if tree is None:
            return comfy_kitchen.flash_attention_decode_gqa(q, cache.key, cache.value, cache.seqlen)
        # every row attends the committed prefix, then its ancestors and itself through the log-sum-exp
        out, lse = comfy_kitchen.flash_attention_decode_gqa(
            q, cache.key, cache.value, cache.tracker["prefix_seqlen"], return_lse=True, causal=False)
        return comfy_kitchen.flash_attention_decode_tree_merge(
            out, lse, q, k, v, tree.mask_i32[:q.shape[2]], torch.empty_like(out))

    def _can_use_gqa_spec_attend(self, x, cache, length):
        heads = self.config.num_attention_heads
        kv_heads = self.config.num_key_value_heads
        return (
            x.device.type == "cuda"
            and x.dtype == torch.bfloat16
            and self.comfy_attention.method is None
            and heads > kv_heads
            and heads % kv_heads == 0
            and length * heads * cache.key.shape[2] <= (1 << 22)
        )

    def output(self, x, gate):
        return self.o_proj(x * gate.sigmoid())

    def _can_use_flash_decode(self, x, cache):
        if x.dtype != torch.bfloat16 or self.comfy_attention.method is not None:
            return False
        if isinstance(cache, RingKV) and cache.key.shape[2] > self.sliding_window:
            return False
        return comfy_kitchen.flash_attention_decode_is_available(x.device)

    def forward(self, x, freqs_cis, attention_mask=None, cache=None, enable_graph=False, spec_decode=False, norm=None):
        batch_size, length, _ = x.shape
        q, k, v, gate = self.project(x, norm)
        q, k = self.normalize(q, k, freqs_cis)
        past = cache.index if cache is not None else 0

        if cache is not None and past > 0 and attention_mask is None:
            if length == 1:
                cache.write(k, v)
                if self._can_use_flash_decode(x, cache):
                    out = comfy_kitchen.flash_attention_decode(
                        q.transpose(1, 2),
                        cache.key.transpose(1, 2),
                        cache.value.transpose(1, 2),
                        cache.seqlen,
                    ).reshape(batch_size, 1, self.inner)
                    return self.output(out, gate), cache
                exact_prefix = (not isinstance(cache, RingKV)) or (cache.key.shape[2] <= self.sliding_window) or (past + 1 <= self.sliding_window)
                if not enable_graph and exact_prefix:
                    valid = min(past + 1, cache.key.shape[2])
                    return self.output(self.attend(q, cache.key[:, :, :valid], cache.value[:, :, :valid], None), gate), cache
                mask = cache.get_mask(1, x.dtype)
                return self.output(self.attend(q, cache.key, cache.value, mask), gate), cache
            if spec_decode:
                cache.write(k, v)
                if self._kitchen_spec_ok(x, cache, length, enable_graph):
                    return self.output(self._kitchen_spec_attend(q, k, v, cache), gate), cache
                mask = cache.get_mask(length, x.dtype)
                can_slice = not enable_graph and not isinstance(cache, RingKV) and cache.tracker.get("tree") is None
                if can_slice:
                    valid = min(past + length, cache.key.shape[2])
                    kv_k, kv_v, kv_m = cache.key[:, :, :valid], cache.value[:, :, :valid], mask[..., :valid]
                else:
                    kv_k, kv_v, kv_m = cache.key, cache.value, mask
                if self._can_use_gqa_spec_attend(x, cache, length):
                    return self.output(self._gqa_spec_attend(q, kv_k, kv_v, kv_m), gate), cache
                return self.output(self.attend(q, kv_k, kv_v, kv_m), gate), cache

        # Prefill / chunked prefill / masked / uncached path uses chronological keys.
        if cache is not None:
            capacity = cache.key.shape[2]
            if length == 1:
                cache.write(k, v)
                valid = min(past + 1, self.sliding_window if isinstance(cache, RingKV) else capacity)
                if isinstance(cache, RingKV) and past + 1 > valid:
                    slots = torch.arange(past + 1 - valid, past + 1, device=x.device) % capacity
                    k, v = cache.key.index_select(2, slots), cache.value.index_select(2, slots)
                    key_positions = torch.arange(past + 1 - valid, past + 1, device=x.device)
                else:
                    k, v = cache.key[:, :, :valid], cache.value[:, :, :valid]
                    key_positions = torch.arange(valid, device=x.device)
            else:
                valid = min(past, self.sliding_window if isinstance(cache, RingKV) else capacity)
                old_positions = torch.arange(past - valid, past, device=x.device)
                slots = old_positions % capacity if isinstance(cache, RingKV) else old_positions
                old_k = cache.key.index_select(2, slots)
                old_v = cache.value.index_select(2, slots)
                current_k, current_v = k, v
                k, v = torch.cat((old_k, k), 2), torch.cat((old_v, v), 2)
                key_positions = torch.arange(past - valid, past + length, device=x.device)
                keep = min(length, capacity)
                write_slots = torch.arange(past + length - keep, past + length, device=x.device)
                if isinstance(cache, RingKV):
                    write_slots = write_slots % capacity
                cache.key.index_copy_(2, write_slots, current_k[:, :, -keep:])
                cache.value.index_copy_(2, write_slots, current_v[:, :, -keep:])
        else:
            key_positions = torch.arange(length, device=x.device)

        mask = None
        if length > 1 or attention_mask is not None:
            query_positions = torch.arange(past, past + length, device=x.device)
            allowed = key_positions[None, :] <= query_positions[:, None]
            if self.sliding_window is not None:
                allowed &= key_positions[None, :] > query_positions[:, None] - self.sliding_window
            mask = torch.zeros(allowed.shape, device=x.device, dtype=x.dtype).masked_fill_(~allowed, torch.finfo(x.dtype).min)
            if attention_mask is not None:
                padding = attention_mask.index_select(-1, key_positions).to(torch.bool)
                mask = mask[None, None].masked_fill(~padding[:, None, None, :], torch.finfo(x.dtype).min)
        return self.output(self.attend(q, k, v, mask), gate), cache


class MuseGlimmerLayer(nn.Module):
    def __init__(self, config, index, device=None, dtype=None, operations=None):
        super().__init__()
        self.self_attn = MuseGlimmerAttention(config, index, device, dtype, operations)
        self.mlp = MLP(config, device=device, dtype=dtype, ops=operations)
        for name, eps in (("input_layernorm", config.rms_norm_eps), ("post_attention_layernorm", config.post_norm_eps),
                          ("pre_feedforward_layernorm", config.rms_norm_eps), ("post_feedforward_layernorm", config.post_norm_eps)):
            setattr(self, name, MuseNorm(config.hidden_size, eps, centered=True, device=device, dtype=dtype))

    def forward(self, x, freqs_cis, attention_mask=None, cache=None, enable_graph=False, spec_decode=False):
        h, present_kv = self.self_attn(x, freqs_cis, attention_mask, cache, enable_graph=enable_graph, spec_decode=spec_decode,
                                       norm=self.input_layernorm)
        h = self.post_attention_layernorm(h)
        if enable_graph:
            # in-place into the static buffer so CUDA-graph replays land in x
            output = x
            x = torch.add(x, h, out=output)
            x = torch.add(x, self.post_feedforward_layernorm(self.mlp(x, norm=self.pre_feedforward_layernorm)), out=output)
        else:
            x = x + h
            x = x + self.post_feedforward_layernorm(self.mlp(x, norm=self.pre_feedforward_layernorm))
        return x, present_kv


class MuseGlimmerModel(nn.Module):
    fixed_kv = True
    prefetch_dynamic_vbars = True
    graph_dynamic_vbar_blocks = True

    def __init__(self, config, device=None, dtype=None, operations=None):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.embed_tokens = _normed_embedding(operations, config, device, dtype)
        self.layers = nn.ModuleList([MuseGlimmerLayer(config, i, device, dtype, operations) for i in range(config.num_hidden_layers)])
        self.norm = MuseNorm(config.hidden_size, config.rms_norm_eps, device=device, dtype=dtype)
        self.lm_head = operations.Linear(config.hidden_size, config.vocab_size, bias=False, device=device, dtype=dtype)

    def get_dynamic_vram__units(self):
        return (list(self.layers), []) if self.graph_dynamic_vbar_blocks else ([], [])

    def get_past_len(self, past_key_values):
        return past_key_values[0].index

    def compute_freqs_cis(self, position_ids, device):
        return precompute_freqs_cis(self.config.head_dim, position_ids, self.config.rope_theta, device=device)

    def init_decode_buffers(self, batch, device, dtype):
        hidden = torch.empty((batch, 1, self.config.hidden_size), device=device, dtype=dtype)
        positions = torch.zeros((1, 1), device=device, dtype=torch.int64)
        return hidden, rope_matrix(self.compute_freqs_cis(positions, device))

    @staticmethod
    def init_layer_caches(config, layers, batch, max_cache_len, device, execution_dtype, *, ring_extra=0,
                          storage_device=None, pos_rows=None):
        caches = []
        shared = {}
        kv_device = device if storage_device is None else storage_device
        slot_rows = max(SPEC_ROWS, ring_extra, 0 if pos_rows is None else pos_rows)
        for layer in layers:
            window = layer.self_attn.sliding_window
            if window:
                capacity = min(window + ring_extra, max_cache_len)
                cls = MuseRingKV
                geom = ("ring", capacity, window)
            else:
                capacity = max_cache_len
                cls = MuseFixedKV
                geom = ("fixed", capacity, 0)
            if geom not in shared:
                shared[geom] = _shared_kv_state(batch, device, pos_rows=slot_rows)
            pos, seqlen, last_written, tracker = shared[geom]
            shape = (batch, config.num_key_value_heads, capacity, config.head_dim)
            key = torch.zeros(shape, device=kv_device, dtype=execution_dtype)
            val = torch.zeros_like(key)
            if window:
                caches.append(cls(key, val, 0, pos, seqlen, window=window, last_written=last_written, tracker=tracker))
            else:
                caches.append(cls(key, val, 0, pos, seqlen, last_written=last_written, tracker=tracker))
        return caches

    def init_kv_cache(self, batch, max_cache_len, device, execution_dtype, *, ring_extra=0, pos_rows=None):
        return self.init_layer_caches(self.config, self.layers, batch, max_cache_len, device, execution_dtype,
                                      ring_extra=ring_extra, pos_rows=pos_rows)

    def forward(self, x, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None,
                final_layer_norm_intermediate=True, dtype=None, position_ids=None, embeds_info=None,
                past_key_values=None, input_ids=None, decode_buffers=None, freqs_cis=None, graph_owners=None):
        x = self.embed_tokens(x, out_dtype=dtype) if embeds is None else embeds
        seq_len = x.shape[1]
        past_len = self.get_past_len(past_key_values) if past_key_values is not None and len(past_key_values) > 0 else 0
        fixed_kv = past_key_values is not None and len(past_key_values) > 0 and isinstance(past_key_values[0], FixedKV)
        fixed_kv_decode = fixed_kv and past_len > 0 and seq_len == 1 and attention_mask is None
        max_spec = past_key_values[0].position.shape[0] if fixed_kv else SPEC_ROWS
        spec_decode = (
            fixed_kv
            and past_len > 0
            and 2 <= seq_len <= max_spec
            and attention_mask is None
            and all(kv.can_write_in_place(seq_len) for kv in past_key_values)
        )

        if freqs_cis is None:
            if position_ids is None:
                position_ids = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(0)
            freqs_cis = self.compute_freqs_cis(position_ids, x.device)

        enable_graph = self.graph_dynamic_vbar_blocks and (fixed_kv_decode or spec_decode)
        if enable_graph:
            if decode_buffers is None:
                x = x.clone()
                freqs_cis = rope_matrix(freqs_cis)
            else:
                hidden_buffer, rotary_buffer = decode_buffers
                hidden_buffer.copy_(x)
                x = hidden_buffer
                rotary_buffer.copy_(rope_matrix(freqs_cis))
                freqs_cis = rotary_buffer

        intermediate = None
        all_intermediate = None
        only_layers = None
        if intermediate_output is not None:
            if isinstance(intermediate_output, list):
                all_intermediate = []
                only_layers = {i % (len(self.layers) + 1) for i in intermediate_output}
            elif intermediate_output == "all":
                all_intermediate = []
                intermediate_output = None
            elif intermediate_output < 0:
                intermediate_output = len(self.layers) + intermediate_output

        prefetch_modules = (
            [(layer, kv.storage) if kv.storage is not None else layer for layer, kv in zip(self.layers, past_key_values)]
            if fixed_kv else list(self.layers)
        )
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
            prefetch_modules, x.device, {"prefetch_dynamic_vbars": self.prefetch_dynamic_vbars and past_key_values is not None}
        )

        flash_decode_avail = fixed_kv_decode and x.dtype == torch.bfloat16 and comfy_kitchen.flash_attention_decode_is_available(x.device)

        for i, layer in enumerate(self.layers):
            if all_intermediate is not None and (only_layers is None or i in only_layers):
                with comfy.model_prefetch.pause_malloc_graph():
                    all_intermediate.append(x.unsqueeze(1).clone())

            past_kv = past_key_values[i] if past_key_values is not None else None
            if fixed_kv:
                need_mask = False
                if spec_decode:
                    need_mask = not layer.self_attn._kitchen_spec_ok(x, past_kv, seq_len, enable_graph)
                elif fixed_kv_decode:
                    is_ring = isinstance(past_kv, RingKV)
                    oversized_ring = is_ring and past_kv.key.shape[2] > past_kv.window
                    if oversized_ring and (enable_graph or past_len + 1 > past_kv.window):
                        need_mask = True
                    elif enable_graph and not (flash_decode_avail and layer.self_attn.comfy_attention.method is None):
                        need_mask = True
                past_kv.prepare(seq_len, mask_dtype=x.dtype if need_mask else None)

            def core():
                nonlocal x
                with past_kv.cast(x.device) if fixed_kv else contextlib.nullcontext():
                    output, _ = layer(x, freqs_cis, attention_mask, past_kv, enable_graph=enable_graph, spec_decode=spec_decode)
                if enable_graph:
                    if output is not x:
                        x.copy_(output)
                else:
                    x = output

            comfy.model_prefetch.prefetch_queue_pop(
                prefetch_queue, x.device, get_graph_owner(layer, graph_owners), x.dtype,
                core=core, enable_graph=enable_graph, malloc_scope="block",
            )
            if fixed_kv:
                past_kv.advance(seq_len)
            if i == intermediate_output:
                intermediate = x.clone()

        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None, malloc_scope="block")

        if all_intermediate is not None and only_layers is not None and len(self.layers) in only_layers:
            with comfy.model_prefetch.pause_malloc_graph():
                all_intermediate.append(x.unsqueeze(1).clone())

        x = self.norm(x)

        if all_intermediate is not None and only_layers is None:
            all_intermediate.append(x.unsqueeze(1).clone())
        if all_intermediate is not None:
            intermediate = torch.cat(all_intermediate, dim=1)
        if intermediate is not None and final_layer_norm_intermediate:
            intermediate = self.norm(intermediate)
        if past_key_values is not None:
            return x, intermediate, past_key_values
        return x, intermediate


class MuseGlimmer30B(BaseLlama, BaseGenerate, nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config_dict = config_dict.copy()
        dflash_config = config_dict.pop("dflash", None)
        config = MuseGlimmerConfig(**config_dict)
        self.model = MuseGlimmerModel(config, device, dtype, operations)
        self.num_layers = config.num_hidden_layers
        self.dtype = dtype
        self.dflash = None
        self.generation_mode = False
        self.default_suffix_draft = False
        self.default_suffix_min_draft_len = None
        self.default_ema_governor = False
        self.default_dflash_tree_branch_factor = 2
        self.default_dflash_tree_rows = None
        self._kv_opts = (False, 0)
        if dflash_config is not None:
            dflash_config = dict(dflash_config)
            dflash_config.setdefault("mlp_activation", dflash_config.get("hidden_act", "silu"))
            if (dflash_config["hidden_size"] != config.hidden_size
                    or dflash_config["num_target_layers"] != config.num_hidden_layers
                    or dflash_config["vocab_size"] != config.vocab_size):
                raise ValueError("DFlash configuration does not match the target's hidden size, layers, and vocabulary")
            self.dflash = DFlash(SimpleNamespace(**dflash_config), device, dtype, operations)
        decode_units = [self.model.layers, self.model.lm_head] + ([self.dflash] if self.dflash is not None else [])
        for unit in decode_units:
            for m in unit.modules():
                if isinstance(m, comfy.ops.MixedPrecisionOp):
                    m.comfy_gemv_optimized = True
                    if getattr(m, "_combined_linear", None) is not None:
                        m._combined_linear.comfy_gemv_optimized = True

    def get_dynamic_vram__units(self):
        units, last_units = self.model.get_dynamic_vram__units()
        head = self.model.lm_head
        dflash = self.generation_mode in DFLASH_MODES
        hot = [head]
        if dflash and self.dflash is not None:
            hot.extend((self.dflash.norm, self.dflash.candidate_selector))
            units = [[self.dflash.fc, self.dflash.hidden_norm], *self.dflash.layers, *units]
        return [hot, *units], [*last_units, self.model.embed_tokens]

    def get_dynamic_vram__modules(self):
        modules = [self.model]
        if self.generation_mode in DFLASH_MODES and self.dflash is not None:
            modules.append(self.dflash)
        return modules

    def _apply_logit_post(self, logits):
        c = self.model.config
        logits = logits * c.output_multiplier
        return torch.tanh(logits / c.final_logit_softcapping) * c.final_logit_softcapping

    def logits(self, x):
        return self._apply_logit_post(super().logits(x))

    def cache_capacity(self, needed, state):
        managed, _ = self._kv_opts
        if not managed:
            return needed
        capacity = state.get("capacity", (needed + 4095) // 4096 * 4096)
        if needed > capacity:
            raise ValueError(f"The saved cache holds {capacity} tokens but this generation needs {needed}")
        return capacity

    def init_kv_cache(self, batch, max_cache_len, device, execution_dtype, *, ring_extra=None, managed=None, pos_rows=None):
        default_managed, default_extra = self._kv_opts
        use_managed = default_managed if managed is None else managed
        extra = default_extra if ring_extra is None else ring_extra
        storage_device = "meta" if use_managed else None
        caches = self.model.init_layer_caches(
            self.model.config, self.model.layers, batch, max_cache_len, device, execution_dtype,
            ring_extra=extra, storage_device=storage_device, pos_rows=pos_rows,
        )
        if use_managed:
            return KVCacheModel(caches)
        return caches

    def _embed_tokens(self, tokens, dt):
        embed = self.model.embed_tokens
        if (hasattr(embed, "_v")
                and embed.weight_lowvram_function is None
                and len(embed.weight_function) == 0
                and comfy.ops.vbar_above_watermark(embed)):
            return embed.host_rows(tokens, out_dtype=dt)
        return embed(tokens).to(dt)

    def save_generation_state(self, state, cache, ids, generator, capacity, position):
        super().save_generation_state(state, cache, ids, generator, capacity, position)
        state["ring_extra"] = self._kv_opts[1]

    def prefill(self, embeds, past_key_values, position_ids=None, **kwargs):
        inter_tail = kwargs.pop("intermediate_tail", None)
        seq_len = embeds.shape[1]
        if seq_len <= PREFILL_CHUNK_SIZE:
            x, inter, pkv = super().prefill(embeds, past_key_values, position_ids=position_ids, **kwargs)
            if inter is not None and inter_tail is not None and inter.shape[2] > inter_tail:
                inter = inter[:, :, -inter_tail:]
            return x, inter, pkv
        kwargs.pop("decode_buffers", None)
        collected = [] if kwargs.get("intermediate_output") is not None else None
        result = None
        for start in range(0, seq_len, PREFILL_CHUNK_SIZE):
            end = min(start + PREFILL_CHUNK_SIZE, seq_len)
            chunk_pos = position_ids[..., start:end] if position_ids is not None else None
            chunk_kwargs = kwargs
            if collected is not None and inter_tail is not None and end <= seq_len - inter_tail:
                chunk_kwargs = {
                    k: v for k, v in kwargs.items()
                    if k not in ("intermediate_output", "final_layer_norm_intermediate")
                }
            x_chunk, inter_chunk, past_key_values = super().prefill(
                embeds[:, start:end], past_key_values, position_ids=chunk_pos, **chunk_kwargs
            )
            if collected is not None and inter_chunk is not None:
                collected.append(inter_chunk)
            result = (x_chunk, inter_chunk, past_key_values)
        if collected is not None:
            inter = torch.cat(collected, dim=2)
            if inter_tail is not None and inter.shape[2] > inter_tail:
                inter = inter[:, :, -inter_tail:]
            return result[0], inter, result[2]
        return result

    def generate(self, embeds=None, do_sample=True, max_length=256, temperature=1.0, top_k=50, top_p=0.9,
                 min_p=0.0, repetition_penalty=1.0, seed=42, stop_tokens=None, **kwargs):
        mtp = kwargs.pop("mtp", True)
        suffix_draft = kwargs.pop("suffix_draft", self.default_suffix_draft)
        suffix_min_match = kwargs.pop("suffix_min_match", 4)
        suffix_min_draft_len = kwargs.pop("suffix_min_draft_len", self.default_suffix_min_draft_len)
        ema_governor = kwargs.pop("ema_governor", self.default_ema_governor)
        ema_min_tau = kwargs.pop("ema_min_tau", 1.5)
        ema_alpha = kwargs.pop("ema_alpha", 0.2)
        ema_warmup = kwargs.pop("ema_warmup", 8)
        ema_probe_interval = kwargs.pop("ema_probe_interval", 8)
        dflash_tree_branch_factor = kwargs.pop("dflash_tree_branch_factor", self.default_dflash_tree_branch_factor)
        dflash_tree_rows = kwargs.pop("dflash_tree_rows", self.default_dflash_tree_rows)
        drafter = self.dflash if mtp in DFLASH_MODES else None
        if mtp in DFLASH_MODES and drafter is None:
            raise ValueError("This checkpoint has no DFlash drafter")
        if mtp == "dflash16" and MUSE_SPEC_ROWS < 16:
            raise ValueError("DFlash M16 requires a backend with sixteen-row verification support")
        if mtp in TREE_MODES and dflash_tree_rows is not None and not (2 <= dflash_tree_rows <= MAX_TREE_ROWS):
            raise ValueError(f"dflash_tree_rows must be in [2, {MAX_TREE_ROWS}], got {dflash_tree_rows}")
        if max_length <= 0:
            return []
        model_state = kwargs.get("model_state")
        state = model_state.metadata if model_state is not None else None
        initial_tokens = kwargs.get("initial_tokens", [])
        merged_penalty = None
        had_penalty = False
        prev_penalty = None
        if state is not None:
            had_penalty = "penalty_tokens" in state
            prev_penalty = state.get("penalty_tokens")
            merged_penalty = sorted(set(prev_penalty or ()) | set(initial_tokens or ()))
            if merged_penalty:
                state["penalty_tokens"] = merged_penalty
        batch_size = embeds.shape[0] if embeds is not None and embeds.ndim == 3 else 1
        execution_dtype = kwargs.get("execution_dtype")
        dflash_ok = (
            drafter is not None
            and kwargs.get("initial_input_ids") is None
            and batch_size == 1
        )
        try:
            if not dflash_ok:
                ring_extra = state.get("ring_extra", 0) if state is not None else 0
                self._kv_opts = (model_state is not None, ring_extra)
                try:
                    return super().generate(
                        embeds=embeds, do_sample=do_sample, max_length=max_length, temperature=temperature,
                        top_k=top_k, top_p=top_p, min_p=min_p, repetition_penalty=repetition_penalty,
                        seed=seed, stop_tokens=stop_tokens, **kwargs,
                    )
                finally:
                    self._kv_opts = (False, 0)
            sampling = None
            if do_sample and temperature != 0.0:
                sampling = {"temperature": temperature, "top_k": top_k, "top_p": top_p, "min_p": min_p,
                            "seed": seed if seed is not None else 42}
            return self._generate_dflash(
                embeds, max_length, stop_tokens, mtp, sampling=sampling,
                position_ids=kwargs.get("position_ids"),
                initial_tokens=merged_penalty if merged_penalty is not None else initial_tokens,
                prompt_tokens=initial_tokens,
                execution_dtype=execution_dtype,
                repetition_penalty=repetition_penalty,
                presence_penalty=kwargs.get("presence_penalty", 0.0) or 0.0,
                model_state=model_state, drafter=drafter,
                suffix_draft=suffix_draft, suffix_min_match=suffix_min_match,
                suffix_min_draft_len=suffix_min_draft_len,
                ema_governor=ema_governor, ema_min_tau=ema_min_tau, ema_alpha=ema_alpha,
                ema_warmup=ema_warmup, ema_probe_interval=ema_probe_interval,
                dflash_tree_branch_factor=dflash_tree_branch_factor,
                dflash_tree_rows=dflash_tree_rows,
            )
        except Exception:
            if state is not None:
                if had_penalty:
                    state["penalty_tokens"] = prev_penalty
                else:
                    state.pop("penalty_tokens", None)
            raise

    def _generate_dflash(self, embeds, max_length, stop_tokens, mtp, sampling=None, position_ids=None,
                         initial_tokens=(), prompt_tokens=(), execution_dtype=None, repetition_penalty=1.0,
                         presence_penalty=0.0, model_state=None, drafter=None, suffix_draft=False,
                         suffix_min_match=4, suffix_min_draft_len=None, ema_governor=False, ema_min_tau=1.5,
                         ema_alpha=0.2, ema_warmup=8, ema_probe_interval=8, dflash_tree_branch_factor=2,
                         dflash_tree_rows=None):
        if max_length <= 0:
            return []
        device = embeds.device
        cfg = self.model.config
        if stop_tokens is None:
            stop_tokens = cfg.stop_tokens
        dt = execution_dtype if execution_dtype is not None else generate_dtype(device)
        embeds = embeds.to(dt)
        if embeds.ndim == 2:
            embeds = embeds.unsqueeze(0)

        tree_mode = mtp in TREE_MODES
        drafter_cfg = getattr(drafter, "config", None)
        drafter_dcfg = getattr(drafter_cfg, "dflash_config", None) if drafter_cfg is not None else None
        drafter_block = int(drafter_dcfg.get("block_size", 16)) if isinstance(drafter_dcfg, dict) else min(16, getattr(drafter, "window", 16))
        if mtp == "dflash_tree24":
            capacity = 24
            draft_rows = min(16, drafter_block)
        elif mtp == "dflash_tree32":
            capacity = 32
            draft_rows = min(16, drafter_block)
        elif mtp == "dflash_tree":
            if dflash_tree_rows is not None:
                capacity = int(dflash_tree_rows)
            else:
                capacity = 24 if drafter_block >= 16 else min(8, MUSE_SPEC_ROWS)
            draft_rows = min(capacity, drafter_block)
        else:
            capacity = 16 if mtp == "dflash16" else 8
            draft_rows = capacity
        depth_adaptive = mtp == "dflash auto" and MUSE_SPEC_ROWS >= 16
        verify_widths = (8, 16) if depth_adaptive else (capacity,)
        draft_widths = (8, 16) if depth_adaptive else (draft_rows,)
        max_rows = 16 if depth_adaptive else max(8, capacity)
        eff_suffix_min_draft = max(4, draft_rows // 2) if suffix_min_draft_len is None else max(1, int(suffix_min_draft_len))

        managed = model_state is not None
        state = model_state.metadata if managed else {}
        past_length = state.get("length", 0)
        has_saved_cache = "caches" in state
        ring_extra = state.get("ring_extra", 0 if has_saved_cache else max(16, max_rows))
        if ring_extra < max_rows and past_length + embeds.shape[1] + max_length + max_rows - 1 > cfg.sliding_window:
            raise ValueError(
                f"The saved cache was created without speculative ring headroom (ring_extra={ring_extra}); "
                f"start a fresh state or disable DFlash for sequences exceeding sliding_window={cfg.sliding_window}"
            )
        self._kv_opts = (managed, ring_extra)
        try:
            cap = self.cache_capacity(past_length + embeds.shape[1] + max_length + max_rows - 1, state)
            generator = torch.Generator(device=device).manual_seed(sampling["seed"]) if sampling is not None else None
            cache = self.init_kv_cache(
                embeds.shape[0], cap, device, dt, ring_extra=ring_extra, managed=managed,
                pos_rows=max(16, ring_extra, max_rows),
            )
            if isinstance(cache, KVCacheModel):
                cache = cache.load(model_state, device)
                self.restore_generation_state(state, cache, generator)
                pkv = cache.caches
            else:
                pkv = cache
        finally:
            self._kv_opts = (False, 0)

        head = self.model.lm_head

        def verify_logits(x):
            if not head.comfy_cast_weights:
                lg = F.linear(x, head.weight.to(x), None)
            else:
                with comfy.ops.CastBiasWeightContext(head, x, offloadable=True) as (w, _bias):
                    lg = F.linear(x, w)
            return self._apply_logit_post(lg)

        penalized = penalty_active(repetition_penalty, presence_penalty)
        rope_offset = 0 if position_ids is None else int(position_ids[:, -1].max()) + 1 - past_length - embeds.shape[1]
        ftab = rope_matrix(self.model.compute_freqs_cis(torch.arange(rope_offset, cap + rope_offset, device=device, dtype=torch.float).unsqueeze(0), device))

        def freqs_at(p, n=1):
            return ftab[:, :, p:p + n]

        nt_buf = torch.empty((embeds.shape[0], 1), device=device, dtype=torch.long)
        feature_args = {"intermediate_output": drafter.target_layers, "final_layer_norm_intermediate": False}
        x, features, _ = self.prefill(
            embeds, pkv, position_ids, intermediate_tail=drafter.window - 1, **feature_args
        )

        max_ctx = max(1, drafter.window - 1)
        context_length = min(features.shape[2], max_ctx)
        can_skip_drafter = bool(suffix_draft or ema_governor)
        ctx_width = max(max_rows, max_ctx) if can_skip_drafter else max(max_rows, context_length)
        context = torch.empty((embeds.shape[0], ctx_width, cfg.hidden_size * len(drafter.target_layers)), device=device, dtype=dt)
        context[:, :context_length].copy_(features[:, :, -context_length:].transpose(1, 2).flatten(2))
        del features

        draft_states = {
            rows: (
                drafter.init_cache(embeds.shape[0], device, dt, rows),
                torch.full((embeds.shape[0], rows), drafter.mask_token_id, device=device, dtype=torch.long),
                torch.empty((embeds.shape[0], rows, cfg.hidden_size), device=device, dtype=dt),
            )
            for rows in draft_widths
        }
        draft_cache, block_tokens, block_embeds = draft_states[draft_rows]

        lg0 = self.logits(x)[:, -1]
        pen_mask = torch.zeros((lg0.shape[-1],), device=device, dtype=torch.bool) if penalized else None
        if penalized:
            seed_tokens = sorted(set(state.get("penalty_tokens", ())) | set(initial_tokens or ()))
            if seed_tokens:
                pen_mask.index_fill_(0, torch.tensor(seed_tokens, device=device, dtype=torch.long), True)
        if sampling is None:
            if penalized:
                lg0 = torch.where(pen_mask, apply_penalty(lg0, repetition_penalty, presence_penalty), lg0)
            nt_buf.copy_(lg0.argmax(dim=-1, keepdim=True))
        else:
            nt_buf.copy_(self.sample_token(
                lg0, sampling["temperature"], sampling["top_k"], sampling["top_p"], sampling["min_p"],
                repetition_penalty, [], generator, presence_penalty=presence_penalty, penalty_mask=pen_mask,
            ))
        del x, lg0
        if hasattr(self.model.embed_tokens, "_v"):
            vbar = self.model.embed_tokens._v[0]
            comfy.model_management.reset_cast_buffers()
            vbar.set_watermark(vbar.max_size)

        ids = [nt_buf[0].item()]
        if penalized:
            pen_mask.index_fill_(0, nt_buf.reshape(-1), True)
        pos = pkv[0].index
        prefill_end = past_length + embeds.shape[1]

        suffix_index = None
        if isinstance(suffix_draft, SuffixLookupIndex):
            suffix_index = suffix_draft
        elif suffix_draft:
            suffix_index = SuffixLookupIndex(min_match=suffix_min_match)
            if prompt_tokens:
                suffix_index.extend(prompt_tokens)
            suffix_index.append(ids[0])

        governor = None
        if isinstance(ema_governor, BreakEvenGovernor):
            governor = ema_governor
        elif ema_governor:
            governor = BreakEvenGovernor(
                alpha=ema_alpha, min_tau=ema_min_tau, warmup=ema_warmup, probe_interval=ema_probe_interval
            )

        ctx_committer = AsyncContextCommitter(device)
        active_tree = None
        skipped_prev = False

        progress = comfy.utils.ProgressBar(max_length)
        console = tqdm(total=max_length, desc="Generating tokens", initial=1)

        def update_progress(n):
            progress.update(n)
            console.update(n)

        verify_states = {
            rows: (
                torch.zeros((embeds.shape[0], rows), device=device, dtype=torch.long),
                (torch.empty((embeds.shape[0], rows, cfg.hidden_size), device=device, dtype=dt), freqs_at(pos, rows).clone()),
                {} if depth_adaptive else None,
            )
            for rows in verify_widths
        }
        verify_tokens, verify_buffers, graph_owners = verify_states[capacity]

        streaming_vbars = (
            hasattr(self.model.embed_tokens, "_v")
            and comfy.ops.vbar_above_watermark(self.model.embed_tokens)
        )
        use_graph = self.model.graph_dynamic_vbar_blocks and not streaming_vbars
        compile_allocations = use_graph and comfy.model_prefetch.malloc_graph_enabled(device)
        depth_hits = []
        visited_m16 = False

        def set_tree(tree):
            for kv in pkv:
                kv.tracker["tree"] = tree

        def verify_sample(lg, rows, tree=None):
            s = sampling
            row_logits = lg[0] if s is None else lg[0].float()
            if penalized:
                mask = pen_mask.unsqueeze(0).repeat(rows, 1)
                for r in range(1, rows):
                    p = r - 1 if tree is None else tree.parent[r]
                    if p >= 0:
                        mask[r].copy_(mask[p])
                    mask[r].index_fill_(0, verify_tokens[:, r], True)
                row_logits = torch.where(mask, apply_penalty(row_logits, repetition_penalty, presence_penalty), row_logits)
            if s is None:
                return row_logits.argmax(dim=-1).unsqueeze(0)
            return self.sample_token(
                row_logits, s["temperature"], s["top_k"], s["top_p"], s["min_p"],
                1.0, [], generator,
            ).transpose(0, 1)

        def queue_context_replace(new_feats):
            nonlocal context_length
            keep = new_feats.shape[1]
            context_length = keep

            def commit_fn():
                context[:, :max_rows].zero_()
                context[:, :keep].copy_(new_feats)

            ctx_committer.submit(commit_fn)

        def queue_context_append(new_feats):
            nonlocal context_length
            add = new_feats.shape[1]
            prev = context_length
            total = prev + add
            if total <= max_ctx:
                context_length = total

                def commit_fn():
                    context[:, prev:total].copy_(new_feats)
            else:
                keep_new = min(add, max_ctx)
                keep_old = max_ctx - keep_new
                context_length = max_ctx
                tail = new_feats[:, -keep_new:]

                def commit_fn():
                    if keep_old > 0:
                        tmp = context[:, prev - keep_old:prev].clone()
                        context[:, :keep_old].copy_(tmp)
                    context[:, keep_old:max_ctx].copy_(tail)

            ctx_committer.submit(commit_fn)

        def step():
            nonlocal pos, context_length, active_tree, skipped_prev
            rows = capacity

            # 1. Opt-in suffix copy-lookup fast path (skips drafter forward pass completely on hit).
            # Always pads verify_tokens to full `rows` width so target verify stays inside the CUDA graph.
            if suffix_index is not None:
                suffix_tokens, _match_len = suffix_index.lookup(rows - 1, min_draft=eff_suffix_min_draft)
                if suffix_tokens:
                    set_tree(None)
                    valid_len = len(suffix_tokens)
                    verify_tokens[:, :1].copy_(nt_buf)
                    verify_tokens[:, 1:1 + valid_len].copy_(torch.tensor([suffix_tokens], device=device, dtype=torch.long))
                    if 1 + valid_len < rows:
                        verify_tokens[:, 1 + valid_len:rows].fill_(suffix_tokens[-1])
                    ev = self._embed_tokens(verify_tokens, dt)
                    x, features, _ = self.model.forward(
                        None, embeds=ev, attention_mask=None, past_key_values=pkv,
                        freqs_cis=freqs_at(pos, rows),
                        decode_buffers=verify_buffers,
                        graph_owners=graph_owners,
                        **feature_args,
                    )
                    lg = verify_logits(x)
                    toks = lg.argmax(dim=-1) if sampling is None and not penalized else verify_sample(lg, rows)
                    vals = torch.cat((toks[0, :valid_len + 1], verify_tokens[0, 1:1 + valid_len])).tolist()
                    t, dr = vals[:valid_len + 1], vals[valid_len + 1:]

                    accepted_drafts = 0
                    while accepted_drafts < valid_len and dr[accepted_drafts] == t[accepted_drafts]:
                        accepted_drafts += 1
                    keep_rows = accepted_drafts + 1
                    commit = tuple(dr[:accepted_drafts]) + (t[accepted_drafts],)
                    if keep_rows < rows:
                        for kv in pkv:
                            kv.rollback(rows - keep_rows)
                    new_feats = features[:, :, :keep_rows].transpose(1, 2).flatten(2)
                    queue_context_append(new_feats)
                    nt_buf.copy_(toks[:, accepted_drafts:accepted_drafts + 1])
                    if penalized:
                        for r in range(1, keep_rows):
                            pen_mask.index_fill_(0, verify_tokens[:, r], True)
                        pen_mask.index_fill_(0, nt_buf.reshape(-1), True)
                    pos += keep_rows
                    skipped_prev = True
                    return commit

            # 2. Opt-in EMA break-even governor bypass (M=1 target-only decode).
            if governor is not None and not governor.should_draft():
                set_tree(None)
                ev = self._embed_tokens(nt_buf, dt)
                x, features, _ = self.model.forward(
                    None, embeds=ev, attention_mask=None, past_key_values=pkv,
                    freqs_cis=freqs_at(pos, 1), decode_buffers=None,
                    **feature_args,
                )
                lg = verify_logits(x)
                toks = lg.argmax(dim=-1) if sampling is None and not penalized else verify_sample(lg, 1)
                tok = int(toks[0, 0].item())
                new_feats = features[:, :, :1].transpose(1, 2).flatten(2)
                queue_context_append(new_feats)
                nt_buf.copy_(toks[:, :1])
                if penalized:
                    pen_mask.index_fill_(0, nt_buf.reshape(-1), True)
                pos += 1
                skipped_prev = True
                governor.record_bypass_step()
                return (tok,)

            # 3. DFlash2 draft + target verify (multi-branch tree or linear chain).
            ctx_committer.wait()
            verify_tokens[:, :1].copy_(nt_buf)
            block_tokens[:, :1].copy_(nt_buf)
            block_embeds.copy_(self._embed_tokens(block_tokens, dt))
            prefill = pos == prefill_end
            d_rows = block_tokens.shape[1]
            use_exact_ctx = prefill or context_length > d_rows
            feature_rows = context_length if use_exact_ctx else d_rows
            if not use_exact_ctx and skipped_prev and context_length < d_rows:
                context[:, context_length:d_rows].zero_()
            draft_graph = use_graph and not prefill and not (skipped_prev and use_exact_ctx)
            skipped_prev = False

            if tree_mode:
                draft_toks, parent = drafter.forward_tree(
                    block_embeds, context[:, :feature_rows], pos, context_length, draft_cache,
                    head, nt_buf, enable_graph=draft_graph, graph_owners=graph_owners,
                    branch_factor=dflash_tree_branch_factor, max_nodes=rows,
                )
                actual_rows = len(parent)
                if active_tree is None or active_tree.rows != actual_rows:
                    active_tree = DraftTree(parent, device)
                else:
                    active_tree.update_from_parents(parent)
                set_tree(active_tree)
                verify_tokens[:, 1:actual_rows].copy_(draft_toks)
                ev = self._embed_tokens(verify_tokens[:, :actual_rows], dt)
                verify_freqs = ftab.index_select(2, active_tree.positions[0, :actual_rows] + pos)
                x, features, _ = self.model.forward(
                    None, embeds=ev, attention_mask=None, past_key_values=pkv,
                    freqs_cis=verify_freqs,
                    decode_buffers=verify_buffers if actual_rows == rows else None,
                    graph_owners=graph_owners if actual_rows == rows else None,
                    **feature_args,
                )
                lg = verify_logits(x)
                toks = lg.argmax(dim=-1) if sampling is None and not penalized else verify_sample(lg, actual_rows, tree=active_tree)
                vals = torch.cat((toks[0], verify_tokens[0, 1:actual_rows])).tolist()
                t, dr = vals[:actual_rows], vals[actual_rows:]

                path = [0]
                while True:
                    cur = path[-1]
                    nxt = next((c for c in active_tree.children[cur] if dr[c - 1] == t[cur]), None)
                    if nxt is None:
                        break
                    path.append(nxt)
                keep_rows = len(path)
                last_node = path[-1]
                on_chain = last_node == keep_rows - 1
                commit = tuple(dr[r - 1] for r in path[1:]) + (t[last_node],)

                if keep_rows < actual_rows:
                    for kv in pkv:
                        kv.rollback(actual_rows - keep_rows)
                if not on_chain:
                    storages = tuple(kv.storage for kv in pkv if kv.storage is not None)
                    if storages:
                        queue = comfy.model_prefetch.make_prefetch_queue(
                            [storages], device,
                            {"prefetch_dynamic_vbars": self.model.prefetch_dynamic_vbars},
                        )
                        with contextlib.ExitStack() as casts:
                            comfy.model_prefetch.prefetch_queue_pop(
                                queue, device, storages,
                                core=lambda: [casts.enter_context(kv.cast(device)) for kv in pkv],
                            )
                            for kv in pkv:
                                kv.commit_path(pos, path)
                        comfy.model_prefetch.prefetch_queue_pop(queue, device, None)
                    else:
                        for kv in pkv:
                            with kv.cast(device):
                                kv.commit_path(pos, path)

                if on_chain:
                    accepted_feats = features[:, :, :keep_rows]
                else:
                    path_idx = torch.tensor(path, device=device, dtype=torch.long)
                    accepted_feats = features.index_select(2, path_idx)
                queue_context_replace(accepted_feats.transpose(1, 2).flatten(2))
                nt_buf.copy_(toks[:, last_node:last_node + 1])
                if penalized:
                    for r in path[1:]:
                        pen_mask.index_fill_(0, verify_tokens[:, r], True)
                    pen_mask.index_fill_(0, nt_buf.reshape(-1), True)
                pos += keep_rows
                if governor is not None:
                    governor.record_draft_step(keep_rows)
                return commit

            set_tree(None)
            verify_tokens[:, 1:].copy_(drafter(
                block_embeds, context[:, :feature_rows], pos, context_length, draft_cache,
                head, nt_buf, enable_graph=draft_graph, graph_owners=graph_owners,
            ))

            ev = self._embed_tokens(verify_tokens, dt)
            x, features, _ = self.model.forward(
                None, embeds=ev, attention_mask=None, past_key_values=pkv,
                freqs_cis=freqs_at(pos, rows), decode_buffers=verify_buffers,
                graph_owners=graph_owners, **feature_args,
            )
            lg = verify_logits(x)
            toks = lg.argmax(dim=-1) if sampling is None and not penalized else verify_sample(lg, rows)
            vals = torch.cat((toks[0], verify_tokens[0, 1:])).tolist()
            t, dr = vals[:rows], vals[rows:]

            accepted_drafts = 0
            while accepted_drafts < rows - 1 and dr[accepted_drafts] == t[accepted_drafts]:
                accepted_drafts += 1
            keep_rows = accepted_drafts + 1
            commit = tuple(dr[:accepted_drafts]) + (t[accepted_drafts],)

            if keep_rows < rows:
                for kv in pkv:
                    kv.rollback(rows - keep_rows)

            queue_context_replace(features[:, :, :keep_rows].transpose(1, 2).flatten(2))
            nt_buf.copy_(toks[:, accepted_drafts:accepted_drafts + 1])
            if penalized:
                for r in range(1, keep_rows):
                    pen_mask.index_fill_(0, verify_tokens[:, r], True)
                pen_mask.index_fill_(0, nt_buf.reshape(-1), True)
            pos += keep_rows
            if governor is not None:
                governor.record_draft_step(keep_rows)
            return commit

        try:
            report_generated_tokens(ids)
            while len(ids) < max_length and ids[-1] not in stop_tokens:
                with (comfy.model_prefetch.malloc_graph_scope(device) if compile_allocations else contextlib.nullcontext()):
                    commit = step()
                if depth_adaptive:
                    depth_hits.append(len(commit))
                    if len(depth_hits) == 16:
                        full = sum(n >= 8 for n in depth_hits)
                        next_rows = capacity
                        if capacity == 8 and full >= 3 and (visited_m16 or max_length - len(ids) - len(commit) >= 1024):
                            next_rows = 16
                        elif capacity == 16 and context_length <= 8 and (full <= 1 or sum(depth_hits) / 16 < 4.5):
                            next_rows = 8
                        depth_hits.clear()
                        if next_rows != capacity:
                            ctx_committer.wait()
                            cached_end = pos - context_length
                            cached_positions = torch.arange(max(0, cached_end - drafter.window + 1), cached_end, device=device)
                            old_slots = cached_positions.remainder(drafter.window + capacity)
                            new_slots = cached_positions.remainder(drafter.window + next_rows)
                            next_cache, block_tokens, block_embeds = draft_states[next_rows]
                            for previous, following in zip(draft_cache, next_cache):
                                following.index_copy_(3, new_slots, previous.index_select(3, old_slots))
                            draft_cache = next_cache
                            capacity = next_rows
                            visited_m16 |= capacity == 16
                            verify_tokens, verify_buffers, graph_owners = verify_states[capacity]
                accepted = len(commit)
                commit = list(commit[:max_length - len(ids)])
                stop = next((i for i, tok in enumerate(commit) if tok in stop_tokens), None)
                if stop is not None:
                    del commit[stop + 1:]
                if accepted > len(commit):
                    for kv in pkv:
                        kv.rollback(accepted - len(commit))
                ids.extend(commit)
                if suffix_index is not None:
                    suffix_index.extend(commit)
                report_generated_tokens(ids)
                update_progress(len(commit))
        finally:
            ctx_committer.wait()
            for kv in pkv:
                kv.tracker["tree"] = None
            console.close()
            comfy.model_prefetch.cleanup_prefetch_queues()
        if isinstance(cache, KVCacheModel):
            self.save_generation_state(state, cache, ids, generator, cap, pkv[0].index + rope_offset)
            state["ring_extra"] = ring_extra
        return ids


class _MuseTokenizer:
    @classmethod
    def from_pretrained(cls, data, **kwargs):
        obj = cls()
        if isinstance(data, torch.Tensor):
            raw = bytes(data.tolist()).decode("utf-8")
        elif isinstance(data, bytes):
            raw = data.decode("utf-8")
        else:
            path = Path(data)
            if path.is_dir():
                path = path / "tokenizer.json"
            raw = path.read_text(encoding="utf-8")
        obj.tokenizer = FastTokenizer.from_str(raw)
        return obj

    def __call__(self, text, add_special_tokens=False):
        return self.tokenizer(text, add_special_tokens=add_special_tokens)

    def get_vocab(self):
        return self.tokenizer.get_vocab()

    def decode(self, ids, **kwargs):
        return self.tokenizer.decode(ids, skip_special_tokens=kwargs.get("skip_special_tokens", False))


class MuseGlimmerSDTokenizer(sd1_clip.SDTokenizer):
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        data = tokenizer_data.get("tokenizer_json")
        if data is None:
            data = tokenizer_data.get("tokenizer_path")
        if data is None:
            raise ValueError("Muse Glimmer requires tokenizer_json in the checkpoint or a local tokenizer_path")
        self.tokenizer_json_data = data
        super().__init__(data, embedding_directory=embedding_directory, embedding_size=6656, embedding_key="muse_glimmer",
                         tokenizer_class=_MuseTokenizer, has_start_token=False, has_end_token=False, pad_with_end=False,
                         pad_to_max_length=False, max_length=99999999, min_length=1, pad_token=200018,
                         disable_weights=True, tokenizer_data=tokenizer_data)
        self.stop_token = self.tokenizer.get_vocab()["<|eot|>"]

    def state_dict(self):
        if isinstance(self.tokenizer_json_data, torch.Tensor):
            return {"tokenizer_json": self.tokenizer_json_data}
        return {}


class MuseGlimmerTokenizer(sd1_clip.SD1Tokenizer):
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        super().__init__(embedding_directory=embedding_directory, tokenizer_data=tokenizer_data, name="muse_glimmer", tokenizer=MuseGlimmerSDTokenizer)


class MuseGlimmerClipModel(sd1_clip.SDClipModel):
    def __init__(self, device="cpu", dtype=None, model_options={}):
        super().__init__(device=device, dtype=dtype, layer="last", textmodel_json_config=model_options.get("muse_glimmer_config", {}),
                         special_tokens={"pad": 200018}, layer_norm_hidden_state=False, model_class=MuseGlimmer30B,
                         enable_attention_masks=True, return_attention_masks=True, model_options=model_options)
        self.dtypes = {dtype}

    def set_clip_options(self, options):
        super().set_clip_options(options)
        self.transformer.generation_mode = options.get("mtp", self.transformer.generation_mode)

    def reset_clip_options(self):
        super().reset_clip_options()
        self.transformer.generation_mode = False

    def generate(self, tokens, do_sample, max_length, temperature, top_k, top_p, min_p, repetition_penalty, seed,
                 presence_penalty=0.0, mtp=True):
        if isinstance(tokens, dict):
            tokens = tokens["muse_glimmer"]
        ids = [[t[0] for t in row] for row in tokens]
        state = self.model_state.metadata
        resume = "pending" in state
        if resume:
            if len(ids) != 1:
                raise ValueError("Continuing a saved generation supports one sequence")
            ids[0] = state["pending"] + ids[0]
        embeds, _, _, _ = self.process_tokens(ids, self.execution_device)
        position_ids = None
        if resume:
            position_ids = torch.arange(state["position"], state["position"] + embeds.shape[1], device=embeds.device).unsqueeze(0)
        return self.transformer.generate(
            embeds, do_sample, max_length, temperature, top_k, top_p, min_p,
            repetition_penalty, seed, initial_tokens=ids[0], presence_penalty=presence_penalty,
            position_ids=position_ids, mtp=mtp, model_state=self.model_state,
        )


def muse_glimmer_te(dtype_llama=None, llama_quantization_metadata=None, config=None, dflash_config=None):
    merged_config = dict(config) if config is not None else {}
    if dflash_config is not None:
        merged_config["dflash"] = json.loads(bytes(dflash_config.tolist())) if isinstance(dflash_config, torch.Tensor) else dict(dflash_config)

    class MuseTE(sd1_clip.SD1ClipModel):
        def __init__(self, device="cpu", dtype=None, model_options={}):
            options = dict(model_options)
            if llama_quantization_metadata is not None:
                options["quantization_metadata"] = llama_quantization_metadata
            if merged_config or "muse_glimmer_config" in options:
                options["muse_glimmer_config"] = {**merged_config, **options.get("muse_glimmer_config", {})}
            super().__init__(device=device, dtype=dtype_llama or dtype, name="muse_glimmer", clip_model=MuseGlimmerClipModel, model_options=options)

        def get_dynamic_vram__modules(self):
            return self.muse_glimmer.transformer.get_dynamic_vram__modules()

    return MuseTE


def is_muse_state_dict(sd):
    for prefix in ("model.", "model.language_model."):
        if all(prefix + key in sd for key in ("layers.0.self_attn.gate_proj.weight", "layers.0.post_feedforward_layernorm.weight", "norm.weight")):
            return True
    return False


def normalize_state_dict(sd):
    out = {}
    for key, value in sd.items():
        if key.startswith("model.language_model."):
            key = "model." + key[len("model.language_model."):]
        elif key.startswith("lm_head."):
            key = "model." + key
        out[key] = value
    return out


def checkpoint_config(sd):
    data = sd.pop("muse_glimmer_config", None)
    if data is None:
        return None
    cfg = json.loads(bytes(data.tolist()))
    stops = list(cfg.get("stop_tokens") or [200001])
    if 200008 not in stops:
        stops.append(200008)
    cfg["stop_tokens"] = stops
    return cfg
