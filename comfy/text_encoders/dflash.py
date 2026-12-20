# DFlash2 model math adapted from DFlash, Copyright (c) 2026 Z Lab.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import heapq
import json

import torch
from torch import nn
from torch.nn import functional as F

import comfy.model_prefetch
import comfy.ops
import comfy_kitchen
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention_for_device
from .llama import MLP, RMSNorm, apply_rope, get_graph_owner, precompute_freqs_cis, rope_matrix


class DraftTree:
    """Compact verify tree topology compatible with ``qwen35.VerifyTree`` and arbitrary branching.

    Every node index satisfies ``parent[r] < r`` with ``parent[0] == -1``, which guarantees
    that along any root-to-leaf path ``path = [0, r_1, ..., r_L]`` we have ``r_k >= k``, so
    ascending in-place KV cache compaction never clobbers a later source row (even modulo
    a ring buffer capacity ``>= window + rows``).
    """

    def __init__(self, parent, device):
        self.device = device
        self.rows = len(parent)
        self.mask = None
        self.mask_i32 = None
        self.positions = None
        self.ancestor_bool = None
        self.version = 0
        self.update_from_parents(parent)

    @classmethod
    def from_spec(cls, spec, capacity, device):
        parent = []

        def add(node, p):
            r = len(parent)
            parent.append(p)
            for child in node:
                add(child, r)

        add(spec, -1)
        if len(parent) > capacity:
            raise ValueError(f"Tree spec has {len(parent)} nodes, exceeding capacity {capacity}")
        parent.extend([-1] * (capacity - len(parent)))
        return cls(parent, device)

    def update_from_parents(self, parent):
        if len(parent) != self.rows:
            raise ValueError(f"Expected {self.rows} parents, got {len(parent)}")
        self.parent = list(parent)
        self.children = [[] for _ in range(self.rows)]
        self.depth = [0] * self.rows
        for r in range(self.rows):
            p = self.parent[r]
            if r == 0:
                if p != -1:
                    raise ValueError(f"Tree root parent must be -1, got {p}")
            elif p >= 0:
                if p >= r:
                    raise ValueError(f"Tree parent must satisfy parent[r] < r, got parent[{r}]={p}")
                self.children[p].append(r)
                self.depth[r] = self.depth[p] + 1
        self.fanout = max((len(c) for c in self.children), default=0)

        bits_list = []
        anc_rows = []
        for r in range(self.rows):
            bits = 0
            row = [False] * self.rows
            a = r
            while a >= 0:
                bits |= 1 << a
                row[a] = True
                a = self.parent[a]
            bits_list.append(bits)
            anc_rows.append(row)

        mask_dtype = torch.int32 if self.rows <= 31 else torch.int64
        mask = torch.tensor(bits_list, dtype=mask_dtype, device=self.device)
        positions = torch.tensor([self.depth], dtype=torch.long, device=self.device)
        anc = torch.tensor(anc_rows, dtype=torch.bool, device=self.device)
        # int32 bit pattern for kitchen kernels (read as uint32): row 31 sets the sign bit.
        wrapped = [b - (1 << 32) if b >= (1 << 31) else b for b in bits_list]
        mask_i32 = torch.tensor(wrapped, dtype=torch.int32, device=self.device)
        if self.mask is None:
            self.mask = mask
            self.mask_i32 = mask_i32
            self.positions = positions
            self.ancestor_bool = anc
        else:
            # Preserve tensor addresses across topology updates for CUDA-graph compatibility.
            self.mask.copy_(mask)
            self.mask_i32.copy_(mask_i32)
            self.positions.copy_(positions)
            self.ancestor_bool.copy_(anc)
        self.version += 1


class AsyncContextCommitter:
    """Overlapped side-stream DFlash2 context commit with safe CPU/capture fallback.

    On CUDA (outside stream capture), records a ready event on the main stream, performs
    the context copy and optional projection (e.g. ``fc`` / ``hidden_norm``) on a dedicated
    side stream, and lets the main stream wait on completion only before the next drafter
    call reads the buffer. On CPU or during CUDA graph capture, executes synchronously.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        self._cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.stream = None
        self._ready = None
        self._done = None
        self._pending = False

    def _ensure_stream(self):
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=self.device)
            self._ready = torch.cuda.Event()
            self._done = torch.cuda.Event()

    def submit(self, fn):
        """Schedule ``fn()`` on the side stream when safe, else execute immediately."""
        if not self._cuda or torch.cuda.is_current_stream_capturing():
            fn()
            return
        self._ensure_stream()
        main_stream = torch.cuda.current_stream(self.device)
        if self._pending:
            self.stream.wait_event(self._done)
        self._ready.record(main_stream)
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self._ready)
            fn()
            self._done.record(self.stream)
        self._pending = True

    def wait(self):
        """Ensure any queued side-stream commit is visible to the current stream."""
        if not self._pending:
            return
        if self._cuda and not torch.cuda.is_current_stream_capturing():
            torch.cuda.current_stream(self.device).wait_event(self._done)
        self._pending = False


class DynamicConv(nn.Module):
    def __init__(self, config, device, dtype, ops):
        super().__init__()
        self.group_size = config.dflash_config["conv_group_size"]
        self.kernel_size = config.dflash_config["conv_kernel_size"]
        self.base_kernel = nn.Parameter(torch.empty(2, self.kernel_size, config.hidden_size, device=device, dtype=dtype))
        self.kernel_projection = ops.Linear(config.hidden_size, 2 * self.kernel_size * config.hidden_size // self.group_size, bias=False, device=device, dtype=dtype)

    def convolve(self, x, dynamic, side):
        blocks = x.unflatten(-1, (-1, self.group_size))
        base = comfy.ops.cast_to_input(self.base_kernel, x)[side].unflatten(-1, (-1, self.group_size))
        out = torch.zeros_like(blocks)
        for offset in range(self.kernel_size):
            values = blocks if offset == 0 else F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
            out = out + base[offset] * values
            out = torch.addcmul(out, dynamic[:, :, offset, :, None], values)
        return out.flatten(-2)

    def prepare(self, x):
        kernels = self.kernel_projection(x).unflatten(-1, (2, self.kernel_size, x.shape[-1] // self.group_size))
        return self.convolve(x, kernels[:, :, 0], 0), kernels[:, :, 1]


def folded_attention_ok(q, k, comfy_attention):
    """Whether small-query GQA attention should fold the query groups into rows (CUDA half precision)."""
    heads, kv_heads = q.shape[1], k.shape[1]
    return (
        q.device.type == "cuda"
        and q.dtype in (torch.bfloat16, torch.float16)
        and comfy_attention.method is None
        and heads > kv_heads
        and heads % kv_heads == 0
        and q.shape[2] * heads * k.shape[2] <= (1 << 22)
    )


def gqa_folded_attention(q, k, v, mask):
    """Attention for q [B, H, S, D] over k/v [B, Hk, T, D] with an additive mask broadcastable to [S, T].

    The H/Hk query groups of each KV head become rows of one matmul, so K and V are read once per
    KV head instead of once per query head and the dense mask is broadcast rather than expanded.
    Shapes are static, so it is CUDA-graph safe. Returns [B, S, H*D].
    """
    batch, heads, length, head_dim = q.shape
    kv_heads, cap = k.shape[1], k.shape[2]
    groups = heads // kv_heads
    qf = (q * (head_dim ** -0.5)).reshape(batch, kv_heads, groups * length, head_dim)
    scores = torch.matmul(qf, k.transpose(-1, -2)).view(batch, kv_heads, groups, length, cap)
    if mask is not None:
        scores = scores + mask.view(1, 1, 1, length, cap)
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)
    out = torch.matmul(probs.view(batch, kv_heads, groups * length, cap), v)
    return out.view(batch, kv_heads, groups, length, head_dim).permute(0, 3, 1, 2, 4).reshape(batch, length, heads * head_dim)


class DraftAttention(nn.Module):
    def __init__(self, config, device, dtype, ops):
        super().__init__()
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        for name, heads in (("q_proj", self.heads), ("k_proj", self.kv_heads), ("v_proj", self.kv_heads)):
            setattr(self, name, ops.Linear(config.hidden_size, heads * self.head_dim, bias=False, device=device, dtype=dtype))
        self.o_proj = ops.Linear(self.heads * self.head_dim, config.hidden_size, bias=False, device=device, dtype=dtype)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.comfy_attention = ComfyAttention()

    def forward(self, x, context, context_rope, block_rope, slots, cache, mask, attention):
        q = self.q_norm(self.q_proj(x).unflatten(-1, (self.heads, self.head_dim))).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).unflatten(-1, (self.kv_heads, self.head_dim))).transpose(1, 2)
        v = self.v_proj(x).unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
        q, k = apply_rope(q, k, block_rope)
        kc = self.k_norm(self.k_proj(context).unflatten(-1, (self.kv_heads, self.head_dim))).transpose(1, 2)
        vc = self.v_proj(context).unflatten(-1, (self.kv_heads, self.head_dim)).transpose(1, 2)
        kc = comfy_kitchen.apply_rope_split_half1(kc, context_rope)
        cache[0].index_copy_(2, slots, kc)
        cache[1].index_copy_(2, slots, vc)
        k, v = torch.cat((cache[0], k), dim=2), torch.cat((cache[1], v), dim=2)
        if folded_attention_ok(q, k, self.comfy_attention):
            return self.o_proj(gqa_folded_attention(q, k, v, mask))
        q, k, v = map(AttentionTensorContainer, (q, k, v))
        out = attention(q, k, v, self.heads, mask=mask, skip_reshape=True,
                        enable_gqa=self.heads != self.kv_heads, preferred_attention=self.comfy_attention)
        return self.o_proj(out)


class DraftBlock(nn.Module):
    def __init__(self, config, device, dtype, ops):
        super().__init__()
        self.self_attn = DraftAttention(config, device, dtype, ops)
        self.mlp = MLP(config, device=device, dtype=dtype, ops=ops)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.attention_conv = DynamicConv(config, device, dtype, ops)
        self.mlp_conv = DynamicConv(config, device, dtype, ops)

    def forward(self, x, context, context_rope, block_rope, slots, cache, mask, attention):
        h, kernel = self.attention_conv.prepare(self.input_layernorm(x))
        h = self.self_attn(h, context, context_rope, block_rope, slots, cache, mask, attention)
        x.add_(self.attention_conv.convolve(h, kernel, 1))
        h, kernel = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        x.add_(self.mlp_conv.convolve(self.mlp(h), kernel, 1))


class CandidateSelector(nn.Module):
    def __init__(self, config, device, dtype, ops):
        super().__init__()
        rank = config.dflash_config["selector_rank"]
        self.top_k = config.dflash_config["selector_top_k"]
        self.hidden_projection = ops.Linear(config.hidden_size, rank, bias=False, device=device, dtype=dtype)
        self.predecessor_codebook = ops.Embedding(config.vocab_size, rank, device=device, dtype=dtype)
        self.successor_codebook = ops.Embedding(config.vocab_size, rank, device=device, dtype=dtype)

    def _embed_codebook(self, codebook, indices, dtype):
        values = codebook(indices, out_dtype=dtype)
        if values.dtype != dtype:
            values = values.to(dtype)
        return values

    def forward(self, hidden, logits, anchor):
        unary, candidates = logits.topk(self.top_k, dim=-1, sorted=False)
        hidden = self.hidden_projection(hidden)
        dtype = hidden.dtype
        successor = self._embed_codebook(self.successor_codebook, candidates, dtype)
        unary = unary.to(dtype)
        path = []
        predecessor = anchor[:, 0]
        for i in range(hidden.shape[1]):
            query = self._embed_codebook(self.predecessor_codebook, predecessor, dtype) * hidden[:, i]
            scores = unary[:, i] + torch.bmm(successor[:, i], query.unsqueeze(-1)).squeeze(-1)
            predecessor = candidates[:, i].gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
            path.append(predecessor)
        return torch.stack(path, dim=1)

    def select_tree(self, hidden, logits, anchor, max_nodes, branch_factor=2, preserve_trunk=None):
        """Extract a compact multi-branch draft tree from the bilinear Markov lattice.

        When ``preserve_trunk`` is True (the default whenever ``max_nodes > hidden.shape[1] + 1``,
        e.g. ``max_nodes=24`` or ``32`` on a 16-row DFlash2 block), the entire argmax primary chain
        (nodes ``0..max_depth``) is ALWAYS preserved and remaining node budget is spent on the
        highest expected-gain alternate branches (and their Markov continuations when
        ``branch_factor >= 2``).

        Returns ``(tokens, parent)`` where ``tokens`` has shape ``(1, num_nodes - 1)`` for
        draft nodes ``1..num_nodes-1`` and ``parent`` is a length-``num_nodes`` list with
        ``parent[0] == -1`` and ``parent[r] < r`` for every ``r >= 1``.
        """
        if hidden.shape[0] != 1:
            raise ValueError(f"CandidateSelector.select_tree expects batch_size=1, got {hidden.shape[0]}")
        if max_nodes < 1:
            raise ValueError(f"max_nodes must be >= 1, got {max_nodes}")
        if branch_factor < 1:
            raise ValueError(f"branch_factor must be >= 1, got {branch_factor}")

        max_depth = hidden.shape[1]
        if max_nodes == 1 or max_depth == 0:
            return torch.empty((1, 0), device=hidden.device, dtype=torch.long), [-1]

        if preserve_trunk is None:
            preserve_trunk = max_nodes > max_depth + 1

        unary, candidates = logits.topk(self.top_k, dim=-1, sorted=False)
        hidden = self.hidden_projection(hidden)
        dtype = hidden.dtype
        successor = self._embed_codebook(self.successor_codebook, candidates, dtype)
        unary = unary.to(dtype)
        k_branch = min(branch_factor, self.top_k)

        def expand_scores(depth_idx, pred_token, limit):
            pred_t = torch.tensor([pred_token], device=hidden.device, dtype=torch.long)
            query = self._embed_codebook(self.predecessor_codebook, pred_t, dtype) * hidden[:, depth_idx]
            scores = unary[:, depth_idx] + torch.bmm(successor[:, depth_idx], query.unsqueeze(-1)).squeeze(-1)
            logp = F.log_softmax(scores[0].float(), dim=-1)
            top_lp, top_idx = logp.topk(min(limit, self.top_k), dim=-1, sorted=True)
            top_tok = candidates[0, depth_idx].gather(-1, top_idx)
            return top_lp.tolist(), top_tok.tolist()

        parent = [-1]
        depth = [0]
        draft_tokens = []
        heap = []
        seq = 0
        root_tok = int(anchor[0, 0].item())

        if preserve_trunk:
            # Phase 1: Always retain the full argmax primary trunk (0 -> 1 -> ... -> trunk_len).
            trunk_len = min(max_depth, max_nodes - 1)
            pred = root_tok
            cum_lp = 0.0
            alt_limit = self.top_k if branch_factor >= 2 else 1
            for d in range(trunk_len):
                top_lp, top_tok = expand_scores(d, pred, alt_limit)
                parent.append(d)
                depth.append(d + 1)
                draft_tokens.append(top_tok[0])
                if branch_factor >= 2 and len(top_lp) > 1:
                    for rank in range(1, len(top_lp)):
                        heapq.heappush(heap, (-(cum_lp + top_lp[rank]), d + 1, rank, seq, d, top_tok[rank]))
                        seq += 1
                cum_lp += top_lp[0]
                pred = top_tok[0]

            # Phase 2: Spend remaining node budget on highest expected-gain alternate branches.
            while len(parent) < max_nodes and heap:
                neg_cum, r_depth, _rank, _seq, p_idx, tok = heapq.heappop(heap)
                r_idx = len(parent)
                parent.append(p_idx)
                depth.append(r_depth)
                draft_tokens.append(tok)
                if r_depth < max_depth and len(parent) < max_nodes:
                    alt_cum = -neg_cum
                    child_lp, child_tok = expand_scores(r_depth, tok, min(k_branch, 2))
                    for rank, (lp, c_tok) in enumerate(zip(child_lp, child_tok)):
                        heapq.heappush(heap, (-(alt_cum + lp), r_depth + 1, rank, seq, r_idx, c_tok))
                        seq += 1
        else:
            # Best-first expansion over cumulative Markov log-probabilities guarantees parent[r] < r.
            top_lp, top_tok = expand_scores(0, root_tok, k_branch)
            for rank, (lp, tok) in enumerate(zip(top_lp, top_tok)):
                # Tie-break by rank so the argmax child is always popped first at equal score.
                heapq.heappush(heap, (-lp, 0, rank, seq, 0, tok))
                seq += 1

            while len(parent) < max_nodes and heap:
                neg_cum, d_parent, _rank, _seq, p_idx, tok = heapq.heappop(heap)
                r_idx = len(parent)
                r_depth = d_parent + 1
                parent.append(p_idx)
                depth.append(r_depth)
                draft_tokens.append(tok)
                if r_depth < max_depth and len(parent) < max_nodes:
                    cum_lp = -neg_cum
                    child_lp, child_tok = expand_scores(r_depth, tok, k_branch)
                    for rank, (lp, c_tok) in enumerate(zip(child_lp, child_tok)):
                        heapq.heappush(heap, (-(cum_lp + lp), r_depth, rank, seq, r_idx, c_tok))
                        seq += 1

        return torch.tensor([draft_tokens], device=hidden.device, dtype=torch.long), parent


class DFlash(nn.Module):
    def __init__(self, config, device, dtype, ops):
        super().__init__()
        self.config = config
        self.target_layers = [i + 1 for i in config.dflash_config["target_layer_ids"]]
        self.mask_token_id = config.dflash_config["mask_token_id"]
        self.window = config.sliding_window
        self.fc = ops.Linear(config.hidden_size * len(self.target_layers), config.hidden_size, bias=False, device=device, dtype=dtype)
        self.hidden_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.layers = nn.ModuleList([DraftBlock(config, device, dtype, ops) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, device=device, dtype=dtype)
        self.candidate_selector = CandidateSelector(config, device, dtype, ops)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.pop(prefix + "config", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        destination[prefix + "config"] = torch.tensor(list(json.dumps(vars(self.config)).encode()), dtype=torch.uint8)

    def init_cache(self, batch, device, dtype, block_size=8):
        # Extra slots let padded context writes leave the visible prefix intact.
        shape = (2, batch, self.config.num_key_value_heads, self.window + block_size, self.config.head_dim)
        return [torch.zeros(shape, device=device, dtype=dtype) for _ in self.layers]

    def _run_backbone(self, x, context, pos, context_length, cache, head, enable_graph, graph_owners, select_fn,
                      graph_select=True):
        device = x.device
        block_size = x.shape[1]
        capacity = self.window + block_size
        positions = torch.tensor([pos - context_length, pos], device=device)
        context_rope = torch.empty((1, 1, context.shape[1], self.config.head_dim // 2, 2, 2), device=device, dtype=torch.float32)
        block_rope = torch.empty((1, 1, block_size, self.config.head_dim // 2, 2, 2), device=device, dtype=torch.float32)
        slots = torch.empty(context.shape[1], device=device, dtype=torch.long)
        mask = torch.empty((block_size, capacity + block_size), device=device, dtype=x.dtype)
        attention = optimized_attention_for_device(device, mask=True, small_input=True)
        queue = comfy.model_prefetch.make_prefetch_queue(
            [[self.fc, self.hidden_norm], *self.layers, [head, self.norm, self.candidate_selector]], device,
            {"prefetch_dynamic_vbars": True})
        projected = torch.empty((*context.shape[:-1], self.config.hidden_size), device=device, dtype=x.dtype)

        def project():
            context_pos = torch.arange(context.shape[1], device=device).unsqueeze(0) + positions[0]
            block_pos = torch.arange(block_size, device=device).unsqueeze(0) + positions[1]
            context_rope.copy_(rope_matrix(precompute_freqs_cis(self.config.head_dim, context_pos, self.config.rope_parameters["rope_theta"], device=device)))
            block_rope.copy_(rope_matrix(precompute_freqs_cis(self.config.head_dim, block_pos, self.config.rope_parameters["rope_theta"], device=device)))
            slots.copy_(context_pos[0].remainder(capacity))
            prefix_pos = positions[1] - 1 - (positions[1] - 1 - torch.arange(capacity, device=device)).remainder(capacity)
            keys = torch.cat((prefix_pos, block_pos[0]))
            visible = (keys >= 0) & ((block_pos[0, :, None] - keys).abs() < self.window)
            mask.zero_().masked_fill_(~visible, float("-inf"))
            projected.copy_(self.hidden_norm(self.fc(context)))

        comfy.model_prefetch.prefetch_queue_pop(queue, device, get_graph_owner(self.fc, graph_owners), x.dtype, core=project, enable_graph=enable_graph, malloc_scope="draft")
        for layer, kv in zip(self.layers, cache):
            def core():
                layer(x, projected, context_rope, block_rope, slots, kv, mask, attention)
            comfy.model_prefetch.prefetch_queue_pop(queue, device, get_graph_owner(layer, graph_owners), x.dtype, core=core, enable_graph=enable_graph, malloc_scope="draft")

        def select():
            hidden = self.norm(x)[:, 1:]
            with comfy.ops.CastBiasWeightContext(head, hidden, offloadable=True) as (weight, _bias):
                logits = F.linear(hidden, weight)
            select_fn(hidden, logits)

        comfy.model_prefetch.prefetch_queue_pop(queue, device, get_graph_owner(head, graph_owners), x.dtype, core=select, enable_graph=enable_graph and graph_select, malloc_scope="draft")
        comfy.model_prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="draft")

    def forward(self, x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None):
        block_size = x.shape[1]
        tokens = torch.empty((x.shape[0], block_size - 1), device=x.device, dtype=torch.long)

        def select_chain(hidden, logits):
            tokens.copy_(self.candidate_selector(hidden, logits, anchor))

        self._run_backbone(x, context, pos, context_length, cache, head, enable_graph, graph_owners, select_chain)
        return tokens

    def forward_tree(self, x, context, pos, context_length, cache, head, anchor, enable_graph, graph_owners=None,
                     branch_factor=2, max_nodes=None):
        """Run the drafter backbone and return a multi-branch ``(tokens, parent)`` draft tree."""
        nodes = x.shape[1] if max_nodes is None else max_nodes
        result = {}

        def select_tree_fn(hidden, logits):
            result["tree"] = self.candidate_selector.select_tree(hidden, logits, anchor, nodes, branch_factor=branch_factor)

        # Tree extraction runs host-side heap expansion, so only the final select unit executes eagerly.
        self._run_backbone(x, context, pos, context_length, cache, head, enable_graph, graph_owners, select_tree_fn, graph_select=False)
        return result["tree"]
