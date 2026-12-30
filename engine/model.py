"""MAGI-2 的一次前向计算（单卡，逐层从 Store 取权重）。

结构：40 层，每层 = 注意力 + 前馈，外面各套一层四路残差混合（mHC）。
第 0、1、38、39 层的权重按 视频/音频/文字 各一套；中间 36 层的前馈是 16 头 × 256 专家的 MoE。
层内的行按模态排好序，所以“每种模态一套权重”就是对连续的一段行用一个矩阵。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import codec
from .store import Layer, Store

VIDEO, AUDIO, TEXT = 0, 1, 2
ROWS = 4096  # 逐行运算（归一化、残差混合、门控）每次处理的行数，只影响显存峰值


@dataclass(frozen=True)
class Shape:
    """与官方结构一致；测试用缩小版时才改。"""

    hidden: int = 6144
    head_dim: int = 128
    heads_q: int = 64
    heads_kv: int = 8
    streams: int = 4
    moe_heads: int = 16
    experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    video_channels: int = 48
    audio_channels: int = 64
    time_channels: int = 64

    @property
    def rope_dim(self) -> int:
        """每个头里带位置信息的维数：6144 // 64 = 96，比 head_dim（128）小，剩下的 32 维不旋转。"""
        return self.hidden // self.heads_q


@dataclass(frozen=True)
class Budget:
    """一次放进显卡多少东西。影响速度和显存；对结果只有舍入级别的差别。"""

    head_group: int = 4  # 一次上传几个头的专家
    expert_batch: int = 64  # 一次展开几个专家
    row_batch: int = 32768  # 一次计算多少行（token × 选中的专家）


def _chunks(sizes: list[int], step: int = ROWS):
    """(行区间, 模态)，每段不跨模态。"""
    start = 0
    for modality, size in enumerate(sizes):
        for begin in range(start, start + size, step):
            yield slice(begin, min(begin + step, start + size)), modality
        start += size


def _rms(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def _norm(x: torch.Tensor, weight: torch.Tensor, sizes, dtype) -> torch.Tensor:
    dim = x.shape[-1]
    weight = weight.view(-1, dim)
    out = torch.empty(x.shape, dtype=dtype, device=x.device)
    for rows, modality in _chunks(sizes):
        out[rows] = (_rms(x[rows]) * weight[modality if weight.shape[0] > 1 else 0]).to(dtype)
    return out


def _gated(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """截断的 SwiGLU：gate·sigmoid(1.702·gate)·(up+1)，fp32 计算。会改写传入的两个张量。"""
    left = F.silu(gate.clamp_(max=7.0).float().mul_(1.702), inplace=True)  # = 1.702·gate·sigmoid(1.702·gate)
    return left.mul_(up.clamp_(-7.0, 7.0).float().add_(1).mul_(1 / 1.702))


def _apply(x: torch.Tensor, weight: codec.Weight, matrix: torch.Tensor) -> torch.Tensor:
    return F.linear(codec.rotate(x.to(matrix.dtype)) if weight.rotated else x.to(matrix.dtype), matrix)


def _linear(x: torch.Tensor, weight: codec.Weight, sizes, out_features: int, activation=None) -> torch.Tensor:
    """按模态分组的线性层；``activation`` 在每段算完后立刻执行，省下整份中间结果。"""
    total = weight.length
    grouped = total > out_features
    sections = sizes if grouped else [x.shape[0]]
    out, start = None, 0
    for modality, size in enumerate(sections):
        if not size:
            continue
        matrix = weight.rows(modality * out_features, (modality + 1) * out_features).decode() if grouped else weight.decode()
        for begin in range(start, start + size, ROWS):
            rows = slice(begin, min(begin + ROWS, start + size))
            part = _apply(x[rows], weight, matrix)
            for adapter in weight.lora:
                part = part + adapter.delta(x[rows], modality, out_features).to(part.dtype)
            if activation is not None:
                part = activation(part).to(x.dtype)
            if out is None:
                out = torch.empty(x.shape[0], part.shape[-1], dtype=part.dtype, device=x.device)
            out[rows] = part
        start += size
        del matrix
    return out


def _swiglu(x: torch.Tensor) -> torch.Tensor:
    return _gated(*x.chunk(2, -1))


# --------------------------------------------------------------------------- 注意力


def _rotate_positions(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    half = rope.shape[-1] // 2
    sin, cos = rope[:, None, :half], rope[:, None, half:]
    a, b = x[..., :half], x[..., half : 2 * half]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, x[..., 2 * half :]], -1)


def _plain_attention(q, k, v, heads, scale, options):
    return F.scaled_dot_product_attention(q, k, v, scale=scale)


def _with_sinks(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, attend=_plain_attention, options=None) -> torch.Tensor:
    """带“汇点”的注意力：每个头多一个键，打分恒为 sinks、数值为 0，只分走一部分权重。

    做法是给 q、k 各加 8 维：q 的附加维全为 1，普通键的附加维为 0，汇点键只有附加维有值，
    并把 sinks 拆成几个 bf16 的和以保住精度。这样一次标准的注意力就算完了。
    """
    S, H, D = q.shape
    G = k.shape[1]
    share = H // G
    extra = 8
    left, parts = sinks.double() * math.sqrt(D), []
    for _ in range(4):
        parts.append(left.to(torch.bfloat16))
        left = left - parts[-1].double()
    tail = torch.stack(parts + [torch.zeros_like(parts[0])] * (extra - len(parts)), -1)  # [H, extra]
    out = torch.empty(S, H, D, dtype=torch.bfloat16, device=q.device)
    ones = q.new_ones(S, share, extra)
    for g in range(G):  # 每组 kv 单独算，显存峰值小
        heads = slice(g * share, (g + 1) * share)
        query = torch.cat([q[:, heads], ones], -1).transpose(0, 1)[None]
        key = q.new_zeros(share, S + 1, D + extra)
        key[:, :S, :D] = k[:, g]
        key[:, S, D:] = tail[heads]
        value = v.new_zeros(share, S + 1, D + extra)
        value[:, :S, :D] = v[:, g]
        got = attend(query, key[None], value[None], share, D**-0.5, options)
        out[:, heads] = got[0, ..., :D].transpose(0, 1)
    return out


def _attention(x: torch.Tensor, rope: torch.Tensor, sizes, w: dict, shape: Shape, attend=_plain_attention, options=None) -> torch.Tensor:
    H, G, D = shape.heads_q, shape.heads_kv, shape.head_dim
    x = _norm(x, w["pre_norm"], sizes, x.dtype)
    gate = torch.empty(x.shape[0], H, device=x.device)
    table = w["gate"].view(-1, H, x.shape[-1])
    for rows, modality in _chunks(sizes):
        gate[rows] = torch.sigmoid(F.linear(x[rows].float(), table[modality if table.shape[0] > 1 else 0]))
    qkv = _linear(x, w["qkv"], sizes, (H + 2 * G) * D)
    q, k, v = qkv.split([H * D, G * D, G * D], 1)

    def positioned(t, heads, weight):
        weight, t = weight.view(-1, D), t.reshape(-1, heads, D)
        out = torch.empty(t.shape, dtype=torch.bfloat16, device=t.device)
        for rows, modality in _chunks(sizes):
            normed = _rms(t[rows]) * weight[modality if weight.shape[0] > 1 else 0]
            out[rows] = _rotate_positions(normed, rope[rows]).to(torch.bfloat16)
        return out

    q, k = positioned(q, H, w["q_norm"]), positioned(k, G, w["k_norm"])
    out = _with_sinks(q, k, v.reshape(-1, G, D), w["sinks"], attend, options)
    del q, k, v, qkv
    for rows, _ in _chunks(sizes):
        out[rows] = (out[rows].float() * gate[rows][..., None]).to(torch.bfloat16)
    return _linear(out.flatten(1), w["proj"], sizes, x.shape[-1])


class Attention(torch.nn.Module):
    """一层的注意力。单独成模块，加速节点可以整体替换 ``forward``。

    x [L, hidden]：按 视频、音频、文字 排好序的行，``sizes`` 是各自的行数；rope [L, rope_dim]；
    ``weights``：这一层的 qkv、proj、gate、sinks、pre_norm、q_norm、k_norm。返回 [L, hidden]。
    """

    def __init__(self, shape: Shape, attend=_plain_attention):
        super().__init__()
        self.shape, self.attend = shape, attend

    def forward(self, x, rope, sizes, weights, transformer_options=None):
        return _attention(x, rope, sizes, weights, self.shape, self.attend, transformer_options)


class Block(torch.nn.Module):
    def __init__(self, shape: Shape, attend=_plain_attention):
        super().__init__()
        self.attn = Attention(shape, attend)


def make_blocks(layers: int, shape: Shape, attend=_plain_attention) -> torch.nn.ModuleList:
    return torch.nn.ModuleList(Block(shape, attend) for _ in range(layers))


# --------------------------------------------------------------------------- 专家


def _route(x: torch.Tensor, router: torch.Tensor, bias: torch.Tensor, shape: Shape):
    """x [S, H, d] -> 每个 token、每个头选中的专家编号和权重，都是 [S, H, top_k]。"""
    S, H, d = x.shape
    ids = torch.empty(S, H, shape.top_k, dtype=torch.long, device=x.device)
    probs = torch.empty(S, H, shape.top_k, device=x.device)
    router, bias = router.view(H, shape.experts, d).transpose(1, 2), bias.view(H, 1, shape.experts)
    for begin in range(0, S, ROWS):
        rows = slice(begin, begin + ROWS)
        scores = torch.sigmoid(torch.bmm(x[rows].float().transpose(0, 1), router))  # [H, s, E]
        chosen = (scores + bias).topk(shape.top_k, -1).indices  # 偏置只影响选谁，不影响权重
        picked = F.normalize(scores.gather(-1, chosen), p=1, dim=-1, eps=1e-12) * shape.route_scale
        ids[rows], probs[rows] = chosen.transpose(0, 1), picked.transpose(0, 1)
    return ids, probs


def _run_experts(x: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor, weights, shape: Shape, budget: Budget) -> torch.Tensor:
    """x [S, g, d]、ids/probs [S, g, top_k]，这 g 个头的专家已在显卡上（压缩形式）。

    把（token，专家）配对按专家归拢，行数相近的专家凑一批，补齐后一次批量矩阵乘；
    结果先放回各自的位置再加权求和，所以与分批方式无关，每次运行都一样。
    """
    S, g, d = x.shape
    gate_up, down = weights
    top_k, E = shape.top_k, shape.experts
    inputs = x.flatten(0, 1)
    if gate_up.rotated:
        inputs = codec.rotate(inputs)
    flat = (ids + torch.arange(g, device=x.device)[None, :, None] * E).flatten()
    pairs = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=g * E)
    starts = counts.cumsum(0) - counts
    ranked = torch.argsort(counts, descending=True, stable=True)
    sizes = counts[ranked].tolist()

    total = flat.numel()
    results = torch.empty(total + 1, d, dtype=x.dtype, device=x.device)  # 最后一行接收补齐用的空行
    done = 0
    while done < len(sizes) and sizes[done]:
        width = sizes[done]
        size = max(1, min(budget.expert_batch, budget.row_batch // width))
        while size > 1 and (done + size > len(sizes) or not sizes[done + size - 1]):
            size -= 1
        chosen = ranked[done : done + size]
        w_in, w_out = gate_up.pick(chosen).decode(x.dtype), down.pick(chosen).decode(x.dtype)
        begin, count = starts[chosen][:, None], counts[chosen][:, None]
        for at in range(0, width, budget.row_batch):
            place = torch.arange(at, min(at + budget.row_batch, width), device=x.device)[None]
            real = place < count
            pair = pairs[(begin + place).clamp_(max=total - 1)]
            rows = inputs[(pair // top_k).flatten()].view(*pair.shape, d)
            hidden = _gated(*torch.bmm(rows, w_in.transpose(1, 2)).chunk(2, -1))
            hidden = codec.rotate(hidden.to(x.dtype)) if down.rotated else hidden.to(x.dtype)
            made = torch.bmm(hidden, w_out.transpose(1, 2))
            results[torch.where(real, pair, total).flatten()] = made.flatten(0, 1)
        done += size

    results, probs = results[:total].view(S * g, top_k, d), probs.reshape(S * g, top_k, 1)
    out = torch.empty(S * g, d, dtype=x.dtype, device=x.device)
    for begin in range(0, S * g, ROWS * 4):
        rows = slice(begin, begin + ROWS * 4)
        out[rows] = (results[rows].float() * probs[rows]).sum(1).to(x.dtype)
    return out.view(S, g, d)


def _moe(x: torch.Tensor, layer: Layer, store: Store, w: dict, shape: Shape, budget: Budget) -> torch.Tensor:
    H = shape.moe_heads
    heads = x.view(x.shape[0], H, -1)
    ids, probs = _route(heads, w["router"], w["bias"], shape)
    out = torch.empty_like(heads)
    groups = [(h, min(h + budget.head_group, H)) for h in range(0, H, budget.head_group)]

    def fetch(group):
        return store.fetch(lambda: layer.experts(group[0] * shape.experts, group[1] * shape.experts))

    following = fetch(groups[0])
    for n, (first, last) in enumerate(groups):
        weights = store.ready(following)
        following = fetch(groups[n + 1]) if n + 1 < len(groups) else None  # 边算边传下一组
        out[:, first:last] = _run_experts(heads[:, first:last], ids[:, first:last], probs[:, first:last], weights, shape, budget)
        del weights
    return out.flatten(1)


# --------------------------------------------------------------------------- 一层


def _mix_in(s: torch.Tensor, proj: torch.Tensor, bias: torch.Tensor, sizes):
    """四路残差 [S, n, c] -> (分支输入, 回写系数, 混合矩阵)。混合矩阵用 Sinkhorn 归一成双随机。"""
    S, n, c = s.shape
    proj = proj.view(-1, 2 * n + n * n, n * c)
    inp = torch.empty(S, c, dtype=s.dtype, device=s.device)
    post = torch.empty(S, n, dtype=s.dtype, device=s.device)
    mix = torch.empty(S, n, n, dtype=s.dtype, device=s.device)
    for rows, modality in _chunks(sizes):
        part = s[rows]
        h = F.linear(_rms(part.flatten(1)), proj[modality if proj.shape[0] > 1 else 0]) + bias
        a, b, m = h.split([n, n, n * n], -1)
        m = torch.softmax(m.view(-1, n, n), -1) + 1e-12
        for _ in range(20):
            m = m / (m.sum(-2, keepdim=True) + 1e-12)
            m = m / (m.sum(-1, keepdim=True) + 1e-12)
        inp[rows] = torch.einsum("tn,tnc->tc", torch.sigmoid(a).to(s.dtype).float(), part.float()).to(s.dtype)
        post[rows], mix[rows] = (2 * torch.sigmoid(b)).to(s.dtype), m.to(s.dtype)
    return inp, post, mix


def _mix_out(s: torch.Tensor, out: torch.Tensor, post: torch.Tensor, mix: torch.Tensor) -> None:
    """把分支输出写回四路残差（原地）。"""
    for begin in range(0, s.shape[0], ROWS):
        rows = slice(begin, begin + ROWS)
        spread = post[rows].float()[..., None] * out[rows].float()[:, None]
        s[rows] = torch.bmm(mix[rows].float(), s[rows].float()).add_(spread).to(s.dtype)


def _dense_weights(layer: Layer) -> tuple[dict, dict, dict]:
    attention = {
        "pre_norm": layer.get("attention.pre_norm.weight"), "gate": layer.get("attention.linear_g.weight"),
        "qkv": layer.weight("attention.linear_qkv"), "proj": layer.weight("attention.linear_proj"),
        "q_norm": layer.get("attention.q_norm.weight"), "k_norm": layer.get("attention.k_norm.weight"),
        "sinks": layer.get("attention.sinks"),
    }
    mixing = {k: layer.get(k) for k in ("mhc_attn.proj.weight", "mhc_attn.bias", "mhc_mlp.proj.weight", "mhc_mlp.bias")}
    mlp = {"pre_norm": layer.get("mlp.pre_norm.weight")}
    if layer.has("mlp.moe_mlp.router.weight"):
        mlp |= {"router": layer.get("mlp.moe_mlp.router.weight"), "bias": layer.get("mlp.moe_mlp.router.expert_bias")}
        mlp |= {n: layer.weight(f"mlp.{n}") for n in (
            "split_linear", "merge_linear", "shared_gate_up_proj", "shared_down_proj",
            "modality_gate_up_proj", "modality_down_proj")}
    else:
        mlp |= {n: layer.weight(f"mlp.{n}") for n in ("gate_up_proj", "down_proj")}
    return attention, mixing, mlp


def _feed_forward(x: torch.Tensor, layer: Layer, store: Store, w: dict, sizes, shape: Shape, budget: Budget) -> torch.Tensor:
    hidden = x.shape[-1]
    groups = w["pre_norm"].numel() // hidden
    x = _norm(x, w["pre_norm"], sizes, x.dtype)
    if "router" not in w:
        inner = w["gate_up_proj"].length // groups
        return _linear(_linear(x, w["gate_up_proj"], sizes, inner, _swiglu), w["down_proj"], sizes, hidden)

    def branch(name: str, count: int) -> torch.Tensor:
        up, down = w[f"{name}_gate_up_proj"], w[f"{name}_down_proj"]
        return _linear(_linear(x, up, sizes, up.length // count, _swiglu), down, sizes, hidden)

    split = w["split_linear"]
    routed = _moe(_linear(x, split, sizes, split.length), layer, store, w, shape, budget)
    routed = _linear(routed, w["merge_linear"], sizes, hidden)
    return routed + (branch("shared", 1) + branch("modality", 3))


# --------------------------------------------------------------------------- 整个模型


def rope_features(coords: torch.Tensor, dim: int) -> torch.Tensor:
    """坐标 [L, 10]（文字序号；t h w；网格 T H W；参考 T H W）-> [sin | cos]。"""
    n = dim // 8
    bands = 1.0 / (10000.0 ** (torch.arange(n, device=coords.device, dtype=torch.float32) / n))
    thw, size, reference = coords[:, 1:4], coords[:, 4:7], coords[:, 7:10]
    scale = torch.where((size == 1) & (reference == 1), 1.0, (reference - 1) / (size - 1))
    centre = (size - 1) / 2
    centre[:, 0] = 0
    position = torch.cat([coords[:, :1], (thw - centre) * scale], -1)
    angle = position[..., None] * bands
    return torch.cat([angle.sin(), angle.cos()], 1).flatten(1)


class Transformer:
    def __init__(self, store: Store, shape: Shape = Shape(), budget: Budget = Budget(), blocks=None, options: dict | None = None):
        self.store, self.shape, self.budget = store, shape, budget
        self.blocks = make_blocks(len(store.tiers), shape) if blocks is None else blocks
        self.options = options or {}

    @torch.no_grad()
    def forward(self, x, text, coords, modality, time_features, tick=lambda layer: None) -> torch.Tensor:
        """x [L, 64] 视频/音频行，text [n, 5120] 文字行（按行序），返回 [L, 64] 的速度（fp32）。"""
        shape, shared = self.shape, self.store.shared
        order = torch.argsort(modality, stable=True)
        sizes = torch.bincount(modality, minlength=3).tolist()
        rope = rope_features(coords, shape.rope_dim)[order]

        # 三种模态各用自己的线性层映射到 4 路残差；前 64 个通道写扩散时间
        L, width = x.shape[0], shape.hidden * shape.streams
        state = torch.empty(L, width, dtype=torch.bfloat16, device=x.device)
        x, times = x[order], time_features[order]
        text_start = L - sizes[TEXT]
        for rows, m in _chunks(sizes):
            name = ("video", "audio", "text")[m]
            weight, bias = shared[f"pre_adapter.{name}_embedder.weight"], shared[f"pre_adapter.{name}_embedder.bias"]
            source = text[rows.start - text_start : rows.stop - text_start] if m == TEXT else x[rows, : weight.shape[1]]
            state[rows] = F.linear(source.float(), weight.float(), bias.float()).to(state.dtype)
        state[:, : times.shape[1]] = times.to(state.dtype)

        streams = state.view(L, shape.streams, shape.hidden)
        for i in range(len(self.store.tiers)):
            tick(i)
            with self.store.layer(i) as layer:
                attention, mixing, mlp = self.store.ready(self.store.fetch(lambda: _dense_weights(layer)))
                inp, post, mix = _mix_in(streams, mixing["mhc_attn.proj.weight"], mixing["mhc_attn.bias"], sizes)
                out = self.blocks[i].attn(inp, rope, sizes, attention, {**self.options, "block_index": i})
                _mix_out(streams, out, post, mix)
                del attention, out
                inp, post, mix = _mix_in(streams, mixing["mhc_mlp.proj.weight"], mixing["mhc_mlp.bias"], sizes)
                out = _feed_forward(inp, layer, self.store, mlp, sizes, shape, self.budget)
                _mix_out(streams, out, post, mix)
                del mixing, mlp, out, inp, post, mix

        result = torch.zeros(L, max(shape.video_channels, shape.audio_channels), device=x.device)
        for rows, m in _chunks(sizes):
            if m != TEXT:
                weight = shared[f"post_adapter.final_linear_{('video', 'audio')[m]}.weight"].float()
                result[rows, : weight.shape[0]] = F.linear(_rms(state[rows]), weight)
        out = torch.empty_like(result)
        out[order] = result
        return out
