"""不需要模型权重、也不需要启动 ComfyUI 的测试（引擎用随机的缩小版模型，跑在 CPU 上）。

运行（在本文件夹里，用 ComfyUI 的 Python）：
  python tests/test_easy_magi2_rh.py
"""

import contextlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
_package = types.ModuleType("easy_magi2_rh")  # 不走 __init__，免得依赖 ComfyUI
_package.__path__ = [str(ROOT)]
sys.modules["easy_magi2_rh"] = _package


def load(name):
    return importlib.import_module(f"easy_magi2_rh.{name}")


assets, media, nodes, tiering = (load(n) for n in ("assets", "media", "nodes", "tiering"))
checkpoint, codec, disk, lora, model, references, sequence, store = (
    load(f"engine.{n}") for n in ("checkpoint", "codec", "disk", "lora", "model", "references", "sequence", "store"))
G = tiering.GIB


def hw(vram, ram):
    return tiering.Hardware(int(vram * G), int(vram * G), int(ram * G), int(ram * G), "测试卡")


def ffmpeg(*args):
    import imageio_ffmpeg

    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *map(str, args)], check=True)


def item(kind, slot, **more):
    return media.MediaItem(kind, slot, **more)


class Folder(unittest.TestCase):
    """带一个假的 ComfyUI 目录。"""

    def setUp(self):
        holder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)
        fake = types.ModuleType("folder_paths")
        for kind in ("input", "output", "temp"):
            (self.root / kind).mkdir()
            setattr(fake, f"get_{kind}_directory", lambda k=kind: str(self.root / k))
        fake.models_dir = str(self.root / "models")
        # 平台的规矩：不许列主模型和 LoRA，不许遍历目录；素材要先 exists 才会同步到本机
        self.listed, self.synced = [], []

        def listing(kind):
            self.assertNotIn(kind, ("diffusion_models", "unet", "loras"))
            self.listed.append(kind)
            root = self.root / "models" / kind
            return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())

        def full_path(kind, name):
            path = self.root / "models" / kind / name
            if not path.is_file():
                raise FileNotFoundError(name)
            return str(path)

        def annotated(name):
            for kind in ("output", "temp", "input"):
                if name.endswith(f"[{kind}]"):
                    return str(self.root / kind / name[: -len(kind) - 3])
            return str(self.root / "input" / name)

        def exists(name):
            cloud = self.root / "cloud" / name
            if cloud.is_file():
                self.synced.append(name)
                shutil.copy(cloud, annotated(name))
            return os.path.exists(annotated(name))

        fake.get_filename_list, fake.get_full_path_or_raise = listing, full_path
        fake.get_annotated_filepath, fake.exists_annotated_filepath = annotated, exists
        patch = mock.patch.dict(sys.modules, {"folder_paths": fake})
        patch.start()
        self.addCleanup(patch.stop)


# --------------------------------------------------------------------------- 引擎

# heads_q × head_dim 要和 hidden 不相等（官方也是这样），否则查不出位置编码宽度用错
SHAPE = model.Shape(hidden=512, head_dim=128, heads_q=8, heads_kv=2, moe_heads=4, experts=8, top_k=2)


def hadamard():
    h = torch.tensor([[1.0, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]])
    return torch.kron(torch.kron(torch.kron(h, h), h), h) / 16


def slow_qtip(packed, group, channel, codebook):
    """按定义逐个 4 bit 解码。"""
    out = torch.empty(packed.shape[0], packed.shape[1] * 4)
    for r, row in enumerate(packed.tolist()):
        before2 = before1 = 0
        for n, nibble in enumerate(x for byte in row for x in (byte & 15, byte >> 4)):
            edge = (before2 & 3) << 8 | before1 << 4 | nibble
            out[r, 2 * n : 2 * n + 2] = codebook[edge]
            before2, before1 = before1, nibble
    return out * group.float().repeat_interleave(64, 1) * channel[:, None]


QTIP, W4A8 = "qtip_tcq_2bit", "asym_w4a8_int8"
E4M3 = torch.float8_e4m3fn
u8 = lambda *shape, top=256: torch.randint(0, top, shape, dtype=torch.uint8)  # noqa: E731


def signed(x):
    return torch.stack([x & 15, x >> 4], -1).flatten(-2).to(torch.int8).add(8).bitwise_and(15).sub(8).float()


def tile(scale):
    """[行, 组] -> NVFP4 的 32x4x4 交错存放（逐个搬，和引擎里的写法无关）。"""
    rows, groups = scale.shape
    out, flat = torch.empty(rows * groups, dtype=E4M3), 0
    for block in range(0, rows, 128):
        for column in range(0, groups, 4):
            for r in range(32):
                for quarter in range(4):
                    for c in range(4):
                        out[flat] = scale[block + quarter * 32 + r, column + c]
                        flat += 1
    return out


def tree_window(codes, rows, columns, bits):
    """分级格式按说明逐列还原：每列是一串 bit，窗口是到这一行为止的最后 12 bit，每 512 行清零。"""
    words = codes.contiguous().numpy().view("<u2").reshape(rows // 16, columns, bits)
    out = torch.zeros(rows, columns, dtype=torch.long)
    for c in range(columns):
        for start in range(0, rows, 512):
            state = 0
            for block in range(start // 16, (start + 512) // 16):
                joined = int("".join(f"{int(w):016b}" for w in words[block, c]), 2)
                for r in range(16):
                    state = (state << bits | joined >> (16 * bits - bits * (r + 1)) & ((1 << bits) - 1)) & 4095
                    out[block * 16 + r, c] = state
    return out


def pack(kind, *lead, inner, scale):
    """随机的压缩权重，返回张量（含 comfy_quant 说明）。"""
    channel, rel = torch.rand(*lead) + 0.5, lambda group: (torch.rand(*lead, inner // group) + 0.5).to(E4M3)
    info = {"format": kind, "convrot_groupsize": 256}
    if kind == QTIP:
        info |= {"trellis_l": 10, "trellis_v": 2, "trellis_r": 2}
        out = {"weight": u8(*lead, inner // 4), "weight_s_rel": rel(64), "weight_s_channel": channel * scale,
               "weight_codebook_qtip": torch.randn(1024, 2)}
    elif kind.endswith("a8_int8"):
        bits = {"w3a8_int8": 3, W4A8: 4, "w5a8_int8": 5, "w6a8_int8": 6}[kind]
        out = {"weight": u8(*lead, inner * bits // 8).view(torch.int8), "weight_s_rel": (rel(16).float() * 4).to(E4M3),
               "weight_s_channel": channel * scale / 30}
        if bits < 5:
            out["weight_codebook"] = torch.linspace(-9, 9, 2**bits)
    elif kind == "int8_tensorwise":
        info["convrot"] = True
        out = {"weight": torch.randint(-127, 128, (*lead, inner), dtype=torch.int8), "weight_scale": channel[..., None] * scale / 60}
    elif kind == "convrot_w4a4":
        out = {"weight": u8(*lead, inner // 2).view(torch.int8), "weight_scale": channel * scale / 4}
    else:  # nvfp4
        whole = lead[:1] if len(lead) == 2 else ()
        out = {"weight": u8(*lead, inner // 2), "weight_scale": rel(16), "weight_scale_2": torch.full(whole, scale / 3)}
    return out | {"comfy_quant": torch.tensor(list(json.dumps(info).encode()), dtype=torch.uint8)}


def pack_experts(kind, count, rows, inner, scale):
    """没有 comfy_quant 说明的几种专家格式，张量名带着各自的后缀。"""
    channel, rel = torch.rand(count, rows) + 0.5, lambda: (torch.rand(count, rows, inner // 64) + 0.5).to(E4M3)
    if kind == "rba_nvfp4":
        return {f".part_{i}.{k}": v for i in range(2) for k, v in {
            "qweight": u8(count // 2, rows, inner // 2),
            "scales_swizzled": (torch.rand(count // 2, rows * inner // 16) * 300 * scale + 1).to(E4M3).view(torch.uint8)}.items()}
    out = {}
    for plane in {"lf_ternary": ["ternary"], "lf_2bit": ["2bit"], "lf_4bit": ["2bit", "res2bit"]}[kind]:
        codes = u8(count, rows, -(-inner // 5), top=243) if plane == "ternary" else u8(count, rows, inner // 4)
        out |= {f".codes_{plane}": codes, f".s_rel_{plane}": rel(), f".s_channel_{plane}": channel * scale}
    return out


def pack_tree(bits, count, sizes):
    """专家编号合在一个张量里的分级格式；sizes 是两块权重的 (行, 列)。"""
    each, out = 1 if bits == 1 else 2, {}
    for b in {1: [1], 2: [2], 4: [2, 4]}[bits]:
        out[f"experts.codes_{b}bit"] = u8(count, sum(r * c * each // 8 for r, c in sizes))
        for name, (rows, inner) in zip(("W_gate_up", "W_down"), sizes):
            out[f"{name}.scale_{b}bit"] = (torch.rand(count, rows) + 0.5) * inner**-0.5 / 60
            if b == 4:
                out[f"{name}.mix_4bit"] = u8(count, rows)
    return out


TABLES = {"table_1bit": torch.randint(-127, 128, (4096,), dtype=torch.int8), "table_2bit": torch.randint(-127, 128, (4096,), dtype=torch.int8),
          "table_4bit": torch.randint(-8000, 8000, (2, 4096), dtype=torch.int16)}


def tiny_model(folder: Path, experts=QTIP, dense=W4A8) -> Path:
    """4 层的随机模型：首尾两层是普通前馈，中间两层是压缩过的 MoE；分成两个文件。"""
    c, state, banks = 512, {}, {}

    def plain(name, *shape):
        state[name] = torch.randn(*shape) / shape[-1] ** 0.5

    def packed(name, kind, *lead, inner):
        if kind == "bf16":
            state[name if len(lead) == 2 else f"{name}.weight"] = (torch.randn(*lead, inner) * inner**-0.5).bfloat16()
        elif kind in ("rba_nvfp4", "lf_ternary", "lf_2bit", "lf_4bit"):
            state.update({name + k: v for k, v in pack_experts(kind, *lead, inner, inner**-0.5).items()})
        elif kind == "group64_int4":
            banks[name] = {f"part{i}": {"q": u8(16, inner // 64, lead[1], 32),
                                        "scale": (torch.rand(16, inner // 64, lead[1]) * inner**-0.5 / 4).bfloat16()} for i in range(2)}
        else:
            state.update({f"{name}.{k}": v for k, v in pack(kind, *lead, inner=inner, scale=inner**-0.5).items()})

    for i in range(4):
        base, n = f"block.layers.{i}", 3 if i in (0, 3) else 1
        for part in ("mhc_attn", "mhc_mlp"):
            plain(f"{base}.{part}.proj.weight", n * 24, 4 * c)
            state[f"{base}.{part}.bias"] = torch.randn(24) * 0.1
        state |= {f"{base}.attention.pre_norm.weight": torch.rand(n * c) + 0.5, f"{base}.attention.sinks": torch.randn(8),
                  f"{base}.attention.q_norm.weight": torch.rand(n * 128) + 0.5,
                  f"{base}.attention.k_norm.weight": torch.rand(n * 128) + 0.5}
        plain(f"{base}.attention.linear_g.weight", n * 8, c)
        packed(f"{base}.attention.linear_qkv", dense, n * 1536, inner=c)
        packed(f"{base}.attention.linear_proj", dense, n * c, inner=1024)
        mlp = f"{base}.mlp"
        if n == 3:
            state[f"{mlp}.pre_norm.weight"] = torch.rand(3 * c) + 0.5
            packed(f"{mlp}.gate_up_proj", dense, 3 * 1024, inner=c)
            packed(f"{mlp}.down_proj", dense, 3 * c, inner=512)
            continue
        state[f"{mlp}.pre_norm.weight"] = torch.rand(3 * c) + 0.5
        for name, rows, inner in (("split_linear", 1024, c), ("merge_linear", c, 1024), ("shared_gate_up_proj", 512, c),
                                  ("shared_down_proj", c, 256), ("modality_gate_up_proj", 3 * 512, c),
                                  ("modality_down_proj", 3 * c, 256)):
            packed(f"{mlp}.{name}", dense, rows, inner=inner)
        plain(f"{mlp}.moe_mlp.router.weight", 32, 256)
        state[f"{mlp}.moe_mlp.router.expert_bias"] = torch.randn(32) * 0.05
        if experts.startswith("tree"):
            state.update({f"{mlp}.moe_mlp.{k}": v for k, v in pack_tree(int(experts[5]), 32, ((512, 256), (256, 256))).items()})
            state.update(TABLES)
        elif experts != "none":
            packed(f"{mlp}.moe_mlp.W_gate_up", experts, 32, 512, inner=256)
            packed(f"{mlp}.moe_mlp.W_down", experts, 32, 256, inner=256)
    for name, inner in (("video", 48), ("audio", 64), ("text", 32)):
        plain(f"pre_adapter.{name}_embedder.weight", 4 * c, inner)
        state[f"pre_adapter.{name}_embedder.bias"] = torch.randn(4 * c) * 0.1
    plain("post_adapter.final_linear_video.weight", 48, 4 * c)
    plain("post_adapter.final_linear_audio.weight", 64, 4 * c)
    folder.mkdir(parents=True, exist_ok=True)
    where = {}
    for part in range(2):
        chosen = {k: v.contiguous() for k, v in list(state.items())[part::2]}
        save_file(chosen, folder / f"part{part}.safetensors")
        where |= dict.fromkeys(chosen, f"part{part}.safetensors")
    (folder / disk.INDEX).write_text(json.dumps({"weight_map": where}))
    if banks:
        for name, files in banks.items():
            for file, tensors in files.items():
                save_file(tensors, folder / f"experts-{name.split('.')[2]}{name[-4:]}-{file}.safetensors")
        (folder / disk.MANIFEST).write_text(json.dumps({"format": "magi2-int4.s4-g64-v1", "banks": {
            name: {"shape": [32, 0, 0], "parts": [[16 * i, 16 * i + 16, f"experts-{name.split('.')[2]}{name[-4:]}-part{i}.safetensors"]
                                                  for i in range(2)]} for name in banks}}))
    return folder


class _Posix(type(Path())):
    """在 Windows 上也用正斜杠写路径，好测 Linux 的分支。"""

    def __str__(self):
        return super().__str__().replace("\\", "/")


class Codec(unittest.TestCase):
    """每种格式都和按定义写的慢速参考实现对比。"""

    def decode(self, tensors, name="x"):
        entries = {k: types.SimpleNamespace(shape=tuple(v.shape), raw=v) for k, v in tensors.items()}
        with mock.patch.object(disk, "read_small", lambda e: bytes(e.raw.tolist())):
            group = checkpoint.describe(entries)
        packed = group.packed[name]
        parts = {k: torch.cat([entries[n].raw for n in group.tensors[p.key]]) for k, p in packed.parts.items()}
        for k, p in packed.parts.items():
            if p.columns:
                parts[k] = parts[k][:, p.columns[0] : p.columns[1]]
        book = tensors.get(packed.book, TABLES.get(packed.book))
        return codec.Weight(parts, packed.kind, None if book is None else codec.FORMATS[packed.kind].book(book), packed.info)

    def same(self, weight, want, pick=True):
        got = weight.decode().float()
        self.assertEqual(got.shape, want.shape)
        self.assertLess((got - want).norm() / want.norm(), 0.006, weight.kind)
        if pick:  # 只有专家会按编号挑选
            torch.testing.assert_close(weight.pick(torch.tensor([2, 1])).decode().float(), got[[2, 1]], rtol=0, atol=0)

    def setUp(self):
        torch.manual_seed(1)

    def marked(self, kind, *lead, inner):
        t = pack(kind, *lead, inner=inner, scale=0.1)
        return t, self.decode({f"x.{k}": v for k, v in t.items()})

    def test_two_bit(self):
        t, weight = self.marked(QTIP, 6, inner=256)
        self.same(weight, slow_qtip(t["weight"], t["weight_s_rel"], t["weight_s_channel"], t["weight_codebook_qtip"]))

    def test_grouped_formats(self):
        for kind, bits in (("w3a8_int8", 3), (W4A8, 4), ("w5a8_int8", 5), ("w6a8_int8", 6)):
            t, weight = self.marked(kind, 5, inner=256)
            raw, low = t["weight"].view(torch.uint8).long(), 2 if bits == 3 else 4
            at = 256 * low // 8
            codes = torch.stack([raw[:, i * low // 8] >> (i * low % 8) & (1 << low) - 1 for i in range(256)], 1)
            if bits != 4:
                high = bits - low
                codes += torch.stack([raw[:, at + i * high // 8] >> (i * high % 8) & (1 << high) - 1 for i in range(256)], 1) << low
            levels = t["weight_codebook"][codes] if bits < 5 else codes.float() - (1 << bits - 1)
            want = (levels * t["weight_s_rel"].float().repeat_interleave(16, 1)).round().clamp(-127, 127)
            self.same(weight, want * t["weight_s_channel"][:, None])

    def test_plain_int8_and_int4(self):
        t, weight = self.marked("int8_tensorwise", 5, inner=256)
        self.assertTrue(weight.rotated)
        self.same(weight, t["weight"].float() * t["weight_scale"])
        t, weight = self.marked("convrot_w4a4", 5, inner=256)
        self.same(weight, signed(t["weight"].view(torch.uint8)) * t["weight_scale"][:, None])

    def test_nvfp4(self):
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
        rel = (torch.rand(3, 256, 16) + 0.5).to(E4M3)
        q = u8(3, 256, 128)
        scale = rel.float().repeat_interleave(16, 2)
        t = pack("nvfp4", 3, 256, inner=256, scale=0.1) | {
            "weight": q, "weight_scale": torch.stack([tile(x) for x in rel]).view(3, 256, 16), "weight_scale_2": torch.tensor([0.1, 0.2, 0.3])}
        weight = self.decode({f"x.{k}": v for k, v in t.items()})
        self.assertFalse(weight.rotated)
        self.same(weight, levels[torch.stack([q >> 4, q & 15], -1).flatten(-2).long()] * scale * t["weight_scale_2"][:, None, None])
        dense = pack("nvfp4", 256, inner=256, scale=0.3) | {"weight": q[0], "weight_scale": tile(rel[0]).view(256, 16)}
        weight = self.decode({f"x.{k}": v for k, v in dense.items()})
        want = levels[torch.stack([q[0] >> 4, q[0] & 15], -1).flatten(-2).long()] * scale[0] * dense["weight_scale_2"]
        self.same(weight, want, pick=False)
        torch.testing.assert_close(weight.rows(128, 256).decode(), weight.decode()[128:], rtol=0, atol=0)
        tiled = torch.stack([tile(x) for x in rel]).view(torch.uint8)
        split = {f"x.part_{i}.{k}": v[i : i + 1] for i in range(3) for k, v in (("qweight", q), ("scales_swizzled", tiled))}
        self.same(self.decode(split), levels[torch.stack([q & 15, q >> 4], -1).flatten(-2).long()] * scale / 1024)

    def test_progressive(self):
        for inner in (256, 512):
            total = {}
            for kind in ("lf_ternary", "lf_2bit", "lf_4bit"):
                t = pack_experts(kind, 3, 4, inner, 0.1)
                want = 0
                for plane in ("ternary",) if kind == "lf_ternary" else ("2bit", "res2bit")[: 1 + (kind == "lf_4bit")]:
                    codes = t[f".codes_{plane}"].long()
                    base, each, levels = (3, 5, [-1.224, 0, 1.224]) if plane == "ternary" else (4, 4, [-1.5104, -0.4528, 0.4528, 1.5104])
                    digits = torch.stack([codes[..., i // each] // base ** (i % each) % base for i in range(inner)], -1)
                    want = want + torch.tensor(levels)[digits] * t[f".s_rel_{plane}"].float().repeat_interleave(64, 2) * t[f".s_channel_{plane}"][..., None]
                total[kind] = self.decode({f"m.W_down{k}": v for k, v in t.items()}, "m.W_down")
                self.assertEqual(total[kind].kind, kind)
                self.same(total[kind], want)

    def test_tree(self):
        sizes = ((512, 256), (256, 256))
        for bits in (1, 2, 4):
            t = {f"mlp.moe_mlp.{k}": v for k, v in pack_tree(bits, 3, ((512, 32), (32, 256))).items()}
            for name in checkpoint.EXPERTS:
                rows, columns = (512, 32) if name.endswith("up") else (32, 256)
                weight = self.decode(t, name)
                want = []
                for e in range(3):
                    if bits < 4:
                        value = TABLES[f"table_{bits}bit"].float()[self.slow_tree(weight.parts["codes"][e], rows, columns, bits)]
                    else:
                        a, b = (self.slow_tree(weight.parts[k][e], rows, columns, 2) for k in ("codes", "codes_more"))
                        table = TABLES["table_4bit"].long()
                        value = ((table[0][a] * 128 + table[1][b] * t[f"{name}.mix_4bit"][e].long()[:, None] + 4096) >> 13).clamp(-127, 127)
                    want.append(value * t[f"{name}.scale_{bits}bit"][e][:, None])
                self.same(weight, torch.stack(want))
        self.assertEqual(sum(r * c for r, c in sizes) % 16, 0)

    @staticmethod
    def slow_tree(codes, rows, columns, bits):
        padded = torch.zeros(512 * columns * bits // 8, dtype=torch.uint8)
        padded[: codes.numel()] = codes
        return tree_window(padded, 512, columns, bits)[:rows]

    def test_redroman(self):
        q, scale, inv = u8(3, 4, 6, 32), torch.rand(3, 4, 6).bfloat16(), torch.rand(3, 256).bfloat16()
        left, right = torch.randn(3, 6, 2).bfloat16(), torch.randn(3, 2, 256).bfloat16()
        want = (signed(q) * scale.float()[..., None]).permute(0, 2, 1, 3).flatten(2)
        plain = {f"x.int4_{i:04d}.{k}": v[i : i + 1] for i in range(3) for k, v in (("q", q), ("scale", scale))}
        self.same(self.decode(plain), want)
        full = plain | {f"x.int4_{i:04d}.{k}": v[i : i + 1] for i in range(3) for k, v in (("inv", inv), ("left", left), ("right", right))}
        self.same(self.decode(full), want * inv.float()[:, None] + left.float() @ right.float())

    @unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA 显卡")
    def test_fast_experts_match_the_plain_code(self):
        experts, E, heads = load("engine.experts"), 6, 2
        program = experts.program("cuda")
        if program is None:
            self.skipTest("这张显卡不支持")
        shape, budget = model.Shape(moe_heads=heads, experts=E, top_k=3), model.Budget(heads, 4, 700)
        for kind in (QTIP, W4A8, "w6a8_int8", "int8_tensorwise"):
            with self.subTest(kind), torch.inference_mode():
                torch.manual_seed(1)
                rows = [self.marked(kind, heads * E, r, inner=n)[1]._map(torch.Tensor.cuda) for r, n in ((4096, 512), (512, 2048))]
                for weight in rows:
                    weight.book = None if weight.book is None else weight.book.cuda()
                x = torch.randn(1500, heads, 512, device="cuda").bfloat16()
                scores = torch.rand(1500, heads, E, device="cuda") * torch.tensor([8.0, 4, 2, 1, 1, 0.5], device="cuda")  # 有热门有冷门
                probs, ids = scores.topk(3)
                self.assertTrue(experts.suits(*rows, 512))
                quick = experts.run(program, experts.prepare(ids, E, (4, 700)), x, probs, rows).float()
                plain = model._run_experts(x, ids, probs, rows, shape, budget).float()
                self.assertLess(float((quick - plain).norm() / plain.norm()), 0.025)

    def test_linux_compiler_finds_its_builtins(self):
        cuda, opened = load("engine.cuda"), []
        with tempfile.TemporaryDirectory() as folder:
            lib = Path(folder, "site-packages/nvidia/cu13/lib")
            lib.mkdir(parents=True)
            for name in ("libnvrtc.so.13", "libnvrtc-builtins.so.13.0"):
                (lib / name).touch()
            with mock.patch.object(sys, "path", [str(Path(folder, "site-packages"))]), \
                 mock.patch.object(cuda.ctypes, "CDLL", lambda path, **mode: opened.append((Path(path).name, bool(mode)))), \
                 mock.patch.object(cuda, "Path", lambda *a: _Posix(*a)):
                cuda._library(["libnvrtc.so.13"])
        self.assertEqual(opened, [("libnvrtc-builtins.so.13.0", True), ("libnvrtc.so.13", False)])

    def test_rotation_is_its_own_inverse(self):
        x = torch.randn(3, 512)
        torch.testing.assert_close(codec.rotate(x), (x.view(3, 2, 256) @ hadamard()).view(3, 512))
        torch.testing.assert_close(codec.rotate(codec.rotate(x)), x, atol=1e-5, rtol=1e-4)

    def test_unknown_format_is_refused(self):
        with self.assertRaisesRegex(ValueError, "暂不支持"):
            self.decode({"x.comfy_quant": torch.tensor(list(b'{"format": "nf4"}'), dtype=torch.uint8)})


def tiny_lora(path: Path, size=0.05, drop=(), **extra) -> Path:
    """给缩小版模型的每一种线性层都配上 LoRA，命名和公开的 MAGI-2 LoRA 一样。"""
    c, state = 512, {}
    dense = {"mlp.gate_up_proj": (c, 1024, 3), "mlp.down_proj": (512, c, 3)}
    routed = {"mlp.split_linear": (c, 1024, 1), "mlp.merge_linear": (1024, c, 1), "mlp.shared_gate_up_proj": (c, 512, 1),
              "mlp.shared_down_proj": (256, c, 1), "mlp.modality_gate_up_proj": (c, 512, 3), "mlp.modality_down_proj": (256, c, 3)}
    for i in range(4):
        n = 3 if i in (0, 3) else 1
        targets = {"attention.linear_qkv": (c, 1536, n), "attention.linear_proj": (1024, c, n)} | (dense if n == 3 else routed)
        for name, (inner, outer, sets) in targets.items():
            lead = (3,) if sets == 3 else ()
            state[f"block.layers.{i}.{name}.lora_A"] = (torch.randn(*lead, 4, inner) * inner**-0.5).bfloat16()
            state[f"block.layers.{i}.{name}.lora_B"] = (torch.randn(*lead, outer, 4) * size).bfloat16()
    state = {k: v for k, v in state.items() if k not in drop} | extra
    save_file(state, path, {"lora_alpha": "8.0", "lora_rank": "4"})
    return path


def shifted(steps, shift):
    t = torch.linspace(1.0, 0.0, steps + 1)
    return shift * t / (1 + (shift - 1) * t)


def euler(network, tokens, video, audio, first_frame, video_ts, audio_ts):
    """官方的采样写法：画面和声音各走各的时间表。用来核对原版采样节点的结果。"""
    def hold(x):
        return x if first_frame is None else torch.cat([first_frame, x[:, 1:]], 1)

    for i in range(len(video_ts) - 1):
        video = hold(video)
        times = video_ts[i].repeat(video.shape[1])
        if first_frame is not None:
            times[0] = 0
        dv, da = tokens.velocity(network, video, times, audio, audio_ts[i].repeat(len(audio)))
        video = hold(video - dv * (video_ts[i] - video_ts[i + 1]))
        audio = audio - da * (audio_ts[i] - audio_ts[i + 1])
    return video, audio


class Engine(Folder):
    def run_model(self, path, tiers, budget, steps=2, loras=()):
        weights = store.Store(path, tiers, "cpu", loras=loras)
        try:
            weights.load()
            torch.manual_seed(3)
            refs = sequence.References([torch.randn(5, 64)], [torch.randn(48, 1, 2, 3)], [], [-1])
            tokens = sequence.Sequence((3, 2, 4), 12.5, 9, torch.randn(6, 32), refs, "cpu")
            weights.begin(steps)
            generator = torch.Generator().manual_seed(7)
            return euler(model.Transformer(weights, SHAPE, budget), tokens, torch.randn(48, 3, 2, 4, generator=generator),
                         torch.randn(9, 64, generator=generator), torch.zeros(48, 1, 2, 4), *(shifted(steps, s) for s in (7.0, 3.0)))
        finally:
            weights.close()

    def test_placement_never_changes_the_result(self):
        torch.manual_seed(0)
        path, budget = tiny_model(self.root / "tiny"), model.Budget(4, 64, 4096)
        video, audio = self.run_model(path, ["vram"] * 4, budget)
        self.assertTrue(torch.isfinite(video).all() and video[:, 1:].std() > 0)
        self.assertEqual(video[:, :1].abs().max(), 0)  # 首帧保持不动
        for tiers in (["ram"] * 4, ["disk"] * 4, ["disk", "vram", "ram", "disk"]):
            again = self.run_model(path, tiers, budget)
            self.assertTrue(torch.equal(video, again[0]) and torch.equal(audio, again[1]), tiers)

    def test_upload_waits_for_its_own_allocation(self):
        """顺序必须是 分配 → 传输流等主流 → 写入。先等再分配时，cudaMallocAsync 给的显存可能还没生效就被写。"""
        weights = store.Store(tiny_model(self.root / "tiny"), ["disk"] * 4, "cpu")
        self.addCleanup(weights.close)
        events, empty = [], torch.empty
        weights._stream = types.SimpleNamespace(wait_stream=lambda main: events.append(f"等{main}"))

        @contextlib.contextmanager
        def side():
            events.append("写入")
            yield

        def allocate(*args, **kwargs):
            events.append("分配")
            return empty(*args, **kwargs)

        with mock.patch.object(weights, "cuda", True), mock.patch.object(weights, "side", side), \
             mock.patch.object(torch.cuda, "current_stream", lambda device=None: "主流"), mock.patch.object(torch, "empty", allocate):
            made = weights.upload([torch.arange(4, dtype=torch.uint8), torch.arange(4, dtype=torch.uint8)], torch.uint8, (2, 4))
        self.assertEqual(events, ["分配", "等主流", "写入"])
        self.assertEqual(made.tolist(), [[0, 1, 2, 3]] * 2)

    def test_raw_codebook_outlives_its_upload(self):
        """码表展开在传输流上排队，原始码表要留到这一层用完，否则显存会被主流提前改写。"""
        weights, books = store.Store(tiny_model(self.root / "tiny"), ["disk"] * 4, "cpu"), []
        self.addCleanup(weights.close)
        weights.load()
        weights.begin(1)
        upload = weights.upload

        def watched(*args):
            made = upload(*args)
            if tuple(made.shape) == (1024, 2):
                books.append(weakref.ref(made))
            return made

        with mock.patch.object(weights, "upload", watched):
            with weights.layer(0):
                pass
            with weights.layer(1) as layer:
                layer.experts(0, 2)
                self.assertTrue(books and all(book() is not None for book in books))

    def test_lora_equals_merged_weights(self):
        """每种格式、每种线性层：加了 LoRA 的输出 = 把 LoRA 合并进完整权重再算。"""
        sizes, strength = [5, 3, 4], 0.7
        for dense in ("bf16", W4A8, "int8_tensorwise", "convrot_w4a4", "nvfp4", "w6a8_int8"):
            torch.manual_seed(0)
            path, file = tiny_model(self.root / f"merge_{dense}", QTIP, dense), tiny_lora(self.root / "a.safetensors", 0.5)
            state = load_file(file)
            self.assertEqual(lora.check(file, checkpoint.read(path, 4)[0], 512), 24)
            weights = store.Store(path, ["vram"] * 4, "cpu", loras=[(file, strength)])
            weights.load()
            used = set()
            for i in range(4):
                with weights.layer(i) as layer:
                    for name in sorted(lora.TARGETS):
                        key = f"block.layers.{i}.{name}"
                        if f"{key}.lora_A" not in state:
                            continue
                        used.add(key)
                        weight, a, b = layer.weight(name), state[f"{key}.lora_A"].float(), state[f"{key}.lora_B"].float()
                        full = codec.rotate(weight.decode().float()) if weight.rotated else weight.decode().float()
                        full = full.view(3 if a.dim() == 3 else 1, -1, full.shape[-1]) + strength * 2 * (b @ a)
                        x = torch.randn(12, full.shape[-1]).bfloat16()
                        got = model._linear(x, weight, sizes, full.shape[1])
                        rows = x.float().split(sizes)
                        want = torch.cat([r @ full[m if len(full) == 3 else 0].T for m, r in enumerate(rows)])
                        with self.subTest(dense=dense, name=key):
                            self.assertLess(float((got - want).norm() / want.norm()), 0.02)
                            weight.lora = ()
                            plain = model._linear(x, weight, sizes, full.shape[1])
                            self.assertGreater(float((plain - want).norm() / want.norm()), 0.1)
            weights.close()
            self.assertEqual(len(used), 24)
            self.assertFalse(weights.adapters)

    def test_old_speed_lora_skips_the_edge_layers(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        layers = [{layer for layer, _ in lora.load(tiny_lora(root / f"{name}.safetensors"), 1.0, "cpu")}
                  for name in ("magi2_dmd2_v3_4-6step_WIP_g0042", "other")]
        self.assertEqual(layers, [{2, 3}, {0, 1, 2, 3}])

    def test_lora_in_the_whole_model(self):
        torch.manual_seed(0)
        path, budget = tiny_model(self.root / "tiny"), model.Budget(4, 64, 4096)
        file = tiny_lora(self.root / "a.safetensors")
        plain = self.run_model(path, ["vram"] * 4, budget)
        first = self.run_model(path, ["vram"] * 4, budget, loras=[(file, 1.0)])
        self.assertFalse(torch.allclose(plain[0], first[0], atol=1e-3))
        again = self.run_model(path, ["disk", "vram", "ram", "disk"], budget, loras=[(file, 1.0)])
        self.assertTrue(torch.equal(first[0], again[0]) and torch.equal(first[1], again[1]))
        cancelled = self.run_model(path, ["vram"] * 4, budget, 1, loras=[(file, 0.0)])
        self.assertTrue(torch.equal(cancelled[0], self.run_model(path, ["vram"] * 4, budget, 1)[0]))

    def test_lora_that_does_not_fit_is_refused(self):
        torch.manual_seed(0)
        groups, x = checkpoint.read(tiny_model(self.root / "tiny"), 4)[0], torch.zeros(4, 512)
        qkv = "block.layers.1.attention.linear_qkv"
        cases = {
            "缺少一半": dict(drop=(f"{qkv}.lora_B",)),
            "对不上": {f"{qkv}.lora_A": torch.zeros(4, 256)},
            "暂不支持": {"block.layers.1.mlp.moe_mlp.W_down.lora_A": x, "block.layers.1.mlp.moe_mlp.W_down.lora_B": x.clone()},
            "不认识": {"diffusion_model.single_blocks.weight": x},
        }
        for words, change in cases.items():
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                lora.check(tiny_lora(self.root / f"{words}.safetensors", **change), groups, 512)
        far = {"block.layers.7.attention.linear_qkv.lora_A": x, "block.layers.7.attention.linear_qkv.lora_B": torch.zeros(1536, 4)}
        with self.assertRaisesRegex(ValueError, "对不上"):
            lora.check(tiny_lora(self.root / "far.safetensors", **far), groups, 512)

    def test_every_format_runs(self):
        budget = model.Budget(4, 64, 4096)
        kinds = [k for k in codec.FORMATS if k != QTIP]
        for kind in kinds:
            with self.subTest(kind):
                torch.manual_seed(0)
                dense = kind if kind in ("bf16", "int8_tensorwise", "convrot_w4a4", "nvfp4", "w6a8_int8") else "bf16"
                path = tiny_model(self.root / kind, kind, dense)
                first, second = (self.run_model(path, tiers, budget, 1) for tiers in (["vram"] * 4, ["disk", "ram", "disk", "ram"]))
                self.assertTrue(torch.isfinite(first[0]).all() and torch.equal(first[0], second[0]))
                self.assertIn(codec.FORMATS[kind].label, checkpoint.label(checkpoint.read(path, 4)[0]))

    def test_partial_models_are_refused(self):
        """平台一次只能选一个文件：只有专家、只有骨干、只是加细残差的都不行。"""
        for kind, base in (("lf_ternary", None), ("tree_1bit", None), ("lf_4bit", "2bit"), ("tree_4bit", "2bit")):
            with self.subTest(kind):
                torch.manual_seed(0)
                whole = tiny_model(self.root / kind, kind, "w6a8_int8")
                state = {k: v for f in whole.glob("*.safetensors") for k, v in load_file(f).items()}
                pieces = {"whole": state, "experts": {k: v for k, v in state.items() if checkpoint.is_expert(k)},
                          "backbone": {k: v for k, v in state.items() if not checkpoint.is_expert(k)}}
                if base:
                    pieces["residual"] = {k: v for k, v in state.items() if not (checkpoint.is_expert(k) and k.endswith("_2bit"))}
                for name, part in pieces.items():
                    save_file(part, self.root / f"{name}.safetensors")
                self.assertEqual(len(assets.main_model(self.root / "whole.safetensors").parts), 1)
                for name in list(pieces)[1:]:
                    with self.assertRaisesRegex(ValueError, "只是模型的一部分"):
                        assets.main_model(self.root / f"{name}.safetensors")

    def test_batch_size_only_changes_rounding(self):
        torch.manual_seed(0)
        x, ids = torch.randn(40, 2, 256).bfloat16(), torch.randint(0, 8, (40, 2, 2))
        ids[..., 1] = (ids[..., 0] + 1) % 8
        probs = torch.rand(40, 2, 2)
        up, down = torch.randn(16, 512, 256).bfloat16() / 16, torch.randn(16, 256, 256).bfloat16() / 16
        pair = codec.make_weight(up), codec.make_weight(down)
        want = torch.zeros(40, 2, 256)
        for t in range(40):
            for h in range(2):
                for k in range(2):
                    e = h * 8 + ids[t, h, k]
                    gate, linear = (up[e].float() @ x[t, h].float()).chunk(2)
                    gate, linear = gate.clamp(max=7), linear.clamp(-7, 7)
                    want[t, h] += probs[t, h, k] * (down[e].float() @ (gate * torch.sigmoid(1.702 * gate) * (linear + 1)))
        for budget in (model.Budget(2, 64, 4096), model.Budget(2, 3, 5)):
            got = model._run_experts(x, ids, probs, pair, SHAPE, budget).float()
            self.assertLess((got - want).norm() / want.norm(), 0.01)

    def test_position_width_follows_the_official_model(self):
        """官方按 hidden // heads_q = 96 维编码位置，每个头剩下的 32 维保持原样。写成 128 会让画面全变噪声。"""
        shape = model.Shape()
        self.assertEqual((shape.head_dim, shape.rope_dim), (128, 96))
        coords = torch.tensor([[3.0, 1.5, 2, 7, 4, 22, 40, 4, 22, 40], [9.0, 0, 0, 0, 28, 1, 1, 1, 1, 1]])
        rope = model.rope_features(coords, shape.rope_dim)
        bands = [10000 ** (-i / 12) for i in range(12)]
        expected = [[p * b for p in row for b in bands] for row in ((3, 1.5, 2 - 10.5, 7 - 19.5), (9, 0, 0, 0))]
        angle = torch.tensor(expected)
        self.assertTrue(torch.allclose(rope, torch.cat([angle.sin(), angle.cos()], -1), atol=1e-5))
        x = torch.randn(2, 8, 128)
        turned = model._rotate_positions(x, rope)
        self.assertTrue(torch.equal(turned[..., 96:], x[..., 96:]))
        self.assertFalse(torch.allclose(turned[..., :96], x[..., :96]))

    def test_fast_experts_cover_every_pair_once(self):
        experts = load("engine.experts")
        counts = np.array([0, 5, 129, 0, 700, 128, 1, 0, 40, 3])
        for size, lines in ((1, 128), (2, 256), (16, 100000)):
            seen = np.zeros(counts.sum(), int)
            starts = np.cumsum(counts) - counts
            for first, last, tiles in experts._plan(counts, size, lines):
                self.assertLessEqual(last - first, size)
                at = 0
                for expert, start, count, slot in tiles:
                    self.assertEqual(slot, at)
                    self.assertTrue(first + expert < last and 0 < count <= 128)
                    self.assertTrue(starts[first + expert] <= start and start + count <= starts[first + expert] + counts[first + expert])
                    seen[start : start + count] += 1
                    at += count
                self.assertLess(at, lines + 128)
            self.assertTrue((seen == 1).all())
        self.assertIsNone(experts.program("cpu"))

    def test_attention_sinks(self):
        torch.manual_seed(0)
        q, k, v, sinks = torch.randn(9, 4, 128), torch.randn(9, 2, 128), torch.randn(9, 2, 128), torch.randn(4) * 3
        got = model._with_sinks(q.bfloat16(), k.bfloat16(), v.bfloat16(), sinks).float()
        score = torch.einsum("shd,thd->hst", q, k.repeat_interleave(2, 1)) / 128**0.5
        score = torch.cat([score, sinks[:, None, None].expand(4, 9, 1)], -1).softmax(-1)[..., :-1]
        want = torch.einsum("hst,thd->shd", score, v.repeat_interleave(2, 1))
        self.assertLess((got - want).norm() / want.norm(), 0.01)

    def test_attention_sinks_as_bias(self):
        """给 INT8 内核用的写法（128 维 + 掩码）和通用写法（136 维）结果一致。"""
        def biased(q, k, v, heads, scale, options, bias):
            self.assertEqual(q.shape[-1], 128)
            return torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=bias, scale=scale).to(q.dtype)

        def plain(q, k, v, heads, scale, options):
            return torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=scale).to(q.dtype)

        biased.takes_bias = lambda options: True
        q, k, v = (torch.randn(9, heads, 128).bfloat16() for heads in (4, 2, 2))
        sinks = torch.randn(4) * 3
        a, b = (model._with_sinks(q.clone(), k, v, sinks, attend) for attend in (biased, plain))
        self.assertTrue(torch.allclose(a.float(), b.float(), atol=2e-2))

    def test_broken_file_is_refused(self):
        path = tiny_model(self.root / "tiny") / "part1.safetensors"
        path.write_bytes(path.read_bytes()[:-5000])
        with self.assertRaisesRegex(ValueError, "不完整"):
            disk.read_index(path.parent)

    def test_lengths(self):
        self.assertEqual(sequence.latent_lengths(10, 25.0), (63, 431))
        self.assertEqual(sequence.latent_lengths(10, 12.5)[0], 32)
        for seconds in (1, 2.5, 5, 7.5, 15):
            for fps in map(float, nodes.FRAME_RATES):
                video, audio = sequence.latent_lengths(seconds, fps)
                self.assertEqual(tiering.output_tokens(640, 352, seconds, fps), video * 40 * 22 + audio + 500)
                shown = 1 + 4 * (video - 1) + sequence.tail_frames(fps)
                self.assertTrue(seconds * fps <= shown < seconds * fps + 4)  # 够长，最多多出不到 4 帧
                self.assertGreaterEqual(audio * 1024 / 44100, shown / fps - 1e-6)


# --------------------------------------------------------------------------- 规划


class Plan(unittest.TestCase):
    def test_container_memory_limit(self):
        """云端容器：按容器上限算，不按宿主机算。"""
        import tempfile

        def put(root, files):
            for name, text in files.items():
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text)

        gb = 1024**3
        with tempfile.TemporaryDirectory() as tmp:
            v2, v1, free = (Path(tmp) / n for n in ("v2", "v1", "free"))
            put(v2, {"memory.max": f"{60 * gb}\n", "memory.current": f"{30 * gb}\n",
                     "memory.stat": f"anon {10 * gb}\ninactive_file {20 * gb}\n"})
            put(v1, {"memory/memory.limit_in_bytes": f"{60 * gb}", "memory/memory.usage_in_bytes": f"{30 * gb}",
                     "memory/memory.stat": f"cache 1\ntotal_inactive_file {5 * gb}\n"})
            put(free, {"memory.max": "max\n", "memory.current": "1\n", "memory.stat": "anon 1\n",
                       "memory/memory.limit_in_bytes": "9223372036854771712", "memory/memory.usage_in_bytes": "1",
                       "memory/memory.stat": "cache 1\n"})
            self.assertEqual(tiering.container_ram(v2), (50 * gb, 60 * gb))
            self.assertEqual(tiering.container_ram(v1), (35 * gb, 60 * gb))
            self.assertIsNone(tiering.container_ram(free))
            self.assertIsNone(tiering.container_ram(Path(tmp) / "none"))

    def test_patched_psutil_is_ignored(self):
        """云平台把 psutil 的可用内存改成 0 时，仍按系统文件和容器上限算。"""
        import tempfile
        from types import SimpleNamespace
        from unittest import mock

        gb, zero = 1024**3, SimpleNamespace(available=0, total=90 * 1024**3)
        with tempfile.TemporaryDirectory() as tmp:
            info = Path(tmp) / "meminfo"
            info.write_text(f"MemTotal:       {503 * 1024**2} kB\nMemFree:  1 kB\nMemAvailable:   {299 * 1024**2} kB\nHugePages_Total:       0\n")
            with mock.patch("psutil.virtual_memory", return_value=zero):
                self.assertEqual(tiering.host_ram(info), (299 * gb, 503 * gb))
                self.assertEqual(tiering.host_ram(Path(tmp) / "none"), (0, 90 * gb))  # 读不到才用 psutil
                host = tiering.host_ram(info)
                with mock.patch.object(tiering, "os", SimpleNamespace(name="posix")), \
                        mock.patch.object(tiering, "host_ram", return_value=host), \
                        mock.patch.object(tiering, "container_ram", return_value=(87 * gb, 90 * gb)):
                    self.assertEqual(tiering.ram_status(), (87 * gb, 90 * gb))

    def test_bigger_machines_stream_less(self):
        layout, last = tiering.nominal_layout(), None
        for vram, ram in ((8, 32), (12, 64), (32, 64), (32, 128), (96, 256)):
            plan = tiering.make_plan(layout, hw(vram, ram), 15000)
            self.assertEqual(len(plan.tiers), 40)
            self.assertLessEqual(plan.vram_used + plan.vram_reserve, vram * G if plan.vram_used else 1 << 62)
            self.assertLessEqual(plan.ram_used + (plan.staging if plan.ram_used else 0), ram * G)
            self.assertEqual(plan.vram_used + plan.ram_used + plan.disk_per_step, sum(layout.layers))
            self.assertTrue(last is None or plan.disk_per_step <= last)
            last = plan.disk_per_step
        self.assertEqual(last, 0)

    def test_disk_layers_are_spread_out(self):
        tiers = tiering.make_plan(tiering.nominal_layout(), hw(32, 90), 15000).tiers
        slow = [i for i, t in enumerate(tiers) if t == "disk"]
        self.assertGreater(len(slow), 1)
        self.assertGreater(slow[-1] - slow[0], 20)

    def test_modes_and_warnings(self):
        layout = tiering.nominal_layout()
        self.assertEqual(tiering.make_plan(layout, hw(32, 128), 15000, mode=tiering.MODE_NO_RAM).count("ram"), 0)
        self.assertEqual(tiering.make_plan(layout, hw(32, 128), 15000, mode=tiering.MODE_STREAM).count("disk"), 40)
        self.assertEqual(tiering.make_plan(layout, hw(8, 32), 15000).refused, "")
        self.assertIn("空闲显存", tiering.make_plan(layout, hw(4, 64), 15000).refused)
        self.assertIn("可用内存", tiering.make_plan(layout, hw(24, 8), 15000).refused)
        # 填的数是在自动值上额外多留，只会更安全
        auto, more = (tiering.make_plan(layout, hw(24, 64), 15000, vram_reserve_gb=x, ram_reserve_gb=x) for x in (0, 2.5))
        self.assertEqual(more.vram_reserve - auto.vram_reserve, int(2.5 * G))
        self.assertEqual(more.ram_reserve - auto.ram_reserve, int(2.5 * G))

    def test_more_tokens_never_cache_more(self):
        kept = [tiering.make_plan(tiering.nominal_layout(), hw(32, 128), n).vram_used for n in range(5000, 90000, 5000)]
        self.assertEqual(kept, sorted(kept, reverse=True))


# --------------------------------------------------------------------------- 素材和提示词


class Media(Folder):
    def test_prompt_tags_match_the_backend(self):
        """提示词框里画成标签的写法，必须正好是后端认的那些。"""
        script = (ROOT / "web" / "feihou_easy_magi2_rh.js").read_text(encoding="utf-8")
        self.assertIn(f"const MENTION = /{media._MENTION.pattern}/gi;", script)
        for word, kind in media._ALIASES.items():
            self.assertIn(f'{word}: "{kind}"', script)

    def test_mentions_skip_empty_cards(self):
        cards = [item("image", 1), item("image", 3), item("video", 2), item("audio", 1)]
        self.assertEqual(media.map_mentions("让@Image1走向@图片3，动作参考@Video2，声音@音频1", cards),
                         "让figure_1走向figure_2，动作参考video_1，声音audio_1")
        with self.assertRaisesRegex(ValueError, "2 号卡片没有素材"):
            media.map_mentions("@Image2", cards)

    def test_first_frame_is_not_numbered(self):
        first, rest = nodes.pick_mode(nodes.MODE_FIRST, [item("image", 1), item("image", 2)])
        self.assertEqual(media.map_mentions("@Image1 里的人拿起 @Image2", rest, first), "首帧画面 里的人拿起 figure_1")

    def gallery(self, **record):
        return json.dumps({"v": 1, "items": [{"type": "image", "slot": 1, "storage": "input", **record}]})

    def test_gallery_cannot_escape_input_folder(self):
        (self.root / "secret.png").write_bytes(b"x")
        for record in ({"filename": "../secret.png"}, {"filename": "a.png", "subfolder": "../.."}, {"filename": "/etc/passwd"},
                       {"filename": "C:/a.png"}, {"filename": "..\\secret.png"}, {"filename": "a.png", "storage": "models"}):
            with self.assertRaisesRegex(ValueError, "素材"):
                media.parse_gallery(self.gallery(**record))
        with self.assertRaisesRegex(ValueError, "数据损坏"):
            media.parse_gallery("{坏的")

    def test_files_are_fetched_from_the_platform(self):
        (self.root / "cloud").mkdir()
        (self.root / "cloud" / "a.png").write_bytes(b"x")
        text = self.gallery(filename="a.png")
        self.assertNotEqual(*[media.signature(text)] * 2)  # nan：还没同步，总是执行
        self.assertEqual(self.synced, [])  # 检查是否变化时不触发下载
        found = media.parse_gallery(text)
        self.assertEqual((self.synced, Path(found[0].path).read_bytes()), (["a.png"], b"x"))
        before = media.signature(text)
        self.assertEqual(before, media.signature(text))
        (self.root / "input" / "a.png").write_bytes(b"xy")
        self.assertNotEqual(before, media.signature(text))
        (self.root / "output" / "b.png").write_bytes(b"x")
        self.assertEqual(Path(media.parse_gallery(self.gallery(filename="b.png", storage="output"))[0].path).parent.name, "output")
        with self.assertRaisesRegex(FileNotFoundError, "重新上传"):
            media.parse_gallery(self.gallery(filename="没有.png"))
        self.assertEqual(media.signature(""), media.signature(""))

    def test_linked_sockets(self):
        tone = lambda s: {"waveform": torch.rand(1, 2, int(44100 * s)) - 0.5, "sample_rate": 44100}  # noqa: E731
        clip = self.root / "clip.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=160x96:r=25:d=3", clip)
        video = types.SimpleNamespace(save_to=lambda out: out.write(clip.read_bytes()))
        sockets = {"image_3": torch.rand(1, 32, 32, 3), "video_1": torch.rand(60, 49, 65, 3), "video_1_audio": tone(5),
                   "video_2": video, "audio_2": tone(3), "image_1": None}
        packed = nodes.FeiHouEasyMAGI2RHMedia().collect("", True, **sockets)[0]
        self.assertEqual([(i.kind, i.slot) for i in packed["items"]], [("image", 3), ("video", 1), ("video", 2), ("audio", 2)])
        (self.root / "input" / "a.png").write_bytes(b"x")
        both = nodes.FeiHouEasyMAGI2RHMedia().collect(json.dumps({"items": [
            {"type": "image", "slot": 1, "filename": "a.png"}, {"type": "image", "slot": 3, "filename": "a.png"}]}), False, **sockets)[0]
        self.assertEqual([(i.kind, i.slot, i.value is None) for i in both["items"]][:2], [("image", 1, True), ("image", 3, False)])
        self.assertFalse(both["video_audio"])
        _, frames, plain, sound = media.prepare([nodes.replace(i) for i in packed["items"]])
        self.assertAlmostEqual(frames.seconds, 60 / 24, delta=0.06)  # 24 帧/秒；多出来的声音剪掉
        self.assertEqual((frames.has_audio, plain.has_audio), (True, False))
        self.assertAlmostEqual(sound.seconds, 3, delta=0.05)
        self.assertEqual(references.video_frames(frames.path).shape[0] % 4, 1)
        with self.assertRaisesRegex(ValueError, "video_2 没有接视频"):
            media.linked_items({"video_2_audio": tone(1)})
        with self.assertRaisesRegex(ValueError, "VIDEO"):
            media.prepare([item("video", 1, value="x")])

    def test_linked_media_and_trim(self):
        clip = self.root / "input" / "clip.mp4"
        ffmpeg("-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=6", "-f", "lavfi", "-i", "sine=d=6", clip)
        cut = item("video", 1, path=str(clip), start=1.0, end=4.0)
        image = item("image", 1, value=torch.rand(1, 40, 60, 3))
        sound = item("audio", 1, value={"waveform": torch.rand(1, 2, 44100 * 3) - 0.5, "sample_rate": 44100})
        media.prepare([image, cut, sound])
        self.assertTrue(abs(cut.seconds - 3) < 0.05 and cut.has_audio and cut.path != str(clip))
        frames = references.video_frames(cut.path)
        self.assertEqual((frames.shape[0] % 4, frames.shape[1] % 16, frames.shape[2] % 16), (1, 0, 0))
        self.assertAlmostEqual(references.audio_wave(sound.path).shape[1] / 44100, 3, places=2)
        self.assertEqual(references.image_frame(image.path).shape[0], 1)
        with self.assertRaisesRegex(ValueError, "2–30 秒"):
            media.prepare([item("video", 1, path=str(clip), start=1.0, end=2.0)])

    def test_output_sizes(self):
        self.assertEqual(nodes.output_size(16 / 9, 640 * 352), (640, 352))
        for aspect in (0.01, 1.0, 21 / 9, 50):
            self.assertTrue(all(v % 16 == 0 and 64 <= v <= 2048 for v in nodes.output_size(aspect, 1280 * 720)))


# --------------------------------------------------------------------------- 文件查找、节点、接口


class Nodes(Folder):
    def install(self, prefix="", modern=False):
        models = self.root / "models"
        for name in ("diffusion_models", "text_encoders", "vae"):
            (models / name).mkdir(parents=True)
        tiny_model(models / "diffusion_models" / "parts")
        whole = {k: v for f in (models / "diffusion_models" / "parts").glob("*.safetensors") for k, v in load_file(f).items()}
        save_file(whole, models / "diffusion_models" / "magi2_w4a8_convrot.safetensors")
        save_file({k: v for k, v in whole.items() if ".moe_mlp." in k and ".router." not in k},
                  models / "diffusion_models" / "experts.safetensors")
        save_file({"x": torch.ones(1)}, models / "diffusion_models" / "sdxl.safetensors")
        for path in ("text_encoders/qwen3.5_27b_nvfp4_awq.safetensors", "text_encoders/a_clip_l.safetensors", "vae/wan2.2_vae.safetensors"):
            (models / path).write_bytes(b"x")
        save_file({f"{prefix}{k}": v for k, v in self.ear(modern).items()}, models / "vae" / "magi2_ear_vae_44k.safetensors")
        save_file({"x": torch.ones(1)}, models / "vae" / "ae.safetensors")

    @staticmethod
    def ear(modern):
        """音频 VAE 的几个关键权重；modern：新版 weight_norm 的键名，并且省掉旋转编码。"""
        names = ("encoder.layers.0", "encoder.layers.7", "decoder.layers.0", "decoder.layers.7")
        g, v = ("parametrizations.weight.original0", "parametrizations.weight.original1") if modern else ("weight_g", "weight_v")
        out = {f"{n}.{g}": torch.ones(2, 1, 1) for n in names} | {f"{n}.{v}": torch.ones(2, 2, 3) for n in names}
        out["transformers.layers.0.self_attn.to_qkv.weight"] = torch.ones(2, 2)
        if not modern:
            out[load("engine.audio_vae").MARK] = 1 / 10000 ** (torch.arange(0, 32, 2) / 32)
        return out

    def load_engine(self, name="magi2_w4a8_convrot.safetensors", audio="magi2_ear_vae_44k.safetensors"):
        return nodes.FeiHouEasyMAGI2RHLoader().load(
            name, "qwen3.5_27b_nvfp4_awq.safetensors", "wan2.2_vae.safetensors", audio, tiering.MODE_AUTO, 0.0, 0.0)[0]

    def test_models_follow_platform_rules(self):
        self.install()
        spec = nodes.FeiHouEasyMAGI2RHLoader.INPUT_TYPES()["required"]
        self.assertEqual((spec["model"][0], spec["model"][1]["rh_resource_model_picker"], spec["model"][1]["default"]), ([], "UNET", "none"))
        lora_spec = nodes.FeiHouEasyMAGI2RHLora.INPUT_TYPES()["required"]["lora"]
        self.assertEqual((lora_spec[0], lora_spec[1]["rh_resource_model_picker"]), ([], "LORA"))
        self.assertEqual([spec[k][1]["default"] for k in ("text_encoder", "video_vae", "audio_vae")],
                         ["qwen3.5_27b_nvfp4_awq.safetensors", "wan2.2_vae.safetensors", "magi2_ear_vae_44k.safetensors"])
        self.assertEqual(set(self.listed), {"text_encoders", "vae"})
        for cls, name in ((nodes.FeiHouEasyMAGI2RHLoader, "model"), (nodes.FeiHouEasyMAGI2RHLora, "lora")):
            self.assertIs(cls.VALIDATE_INPUTS(**{name: "不在列表里.safetensors"}), True)

    def test_no_directory_walks(self):
        for path in [ROOT / "__init__.py", *(ROOT / f"{n}.py" for n in ("assets", "media", "nodes")), *(ROOT / "engine").glob("*.py")]:
            code = path.read_text(encoding="utf-8")
            for word in ("os.walk", "rglob", "scandir", "get_input_directory", "get_folder_paths"):
                self.assertNotIn(word, code, path.name)

    def test_loader_checks(self):
        self.install()
        with mock.patch.object(tiering, "LAYERS", 4):
            engine = self.load_engine()
            self.assertEqual((engine["model"].main.name, engine["audio_stats"]), ("magi2_w4a8_convrot.safetensors", assets.STATS))
            for name, kind, text in (("none", ValueError, "还没有选MAGI-2 主模型"), ("没有.safetensors", FileNotFoundError, "找不到"),
                                     ("sdxl.safetensors", ValueError, "不是 MAGI-2 主模型"), ("experts.safetensors", ValueError, "只是模型的一部分")):
                with self.assertRaisesRegex(kind, text):
                    self.load_engine(name)
            with self.assertRaisesRegex(ValueError, "音频 VAE"):
                self.load_engine(audio="ae.safetensors")

    def test_converted_audio_vae(self):
        self.install(prefix="vae.", modern=True)
        audio = load("engine.audio_vae")
        state = audio.read(self.root / "models" / "vae" / "magi2_ear_vae_44k.safetensors")
        want = self.ear(False)
        self.assertEqual(set(state), set(want))
        self.assertTrue(all(torch.equal(state[k], want[k]) for k in want))

    def test_bundled_statistics(self):
        stats = load_file(assets.STATS)
        self.assertEqual({k: tuple(v.shape) for k, v in stats.items()}, {"mean": (64,), "std": (64,)})
        self.assertTrue((stats["std"] > 0).all())
        self.assertIn("MAGI Model Community License", (assets.STATS.parent / "LICENSE").read_text(encoding="utf-8"))
        self.assertIn("SANDAI PTE. LIMITED", (assets.STATS.parent / "NOTICE").read_text(encoding="utf-8"))

    def test_generate_and_reuse(self):
        self.install()
        calls = []
        pipeline = types.ModuleType("easy_magi2_rh.engine.pipeline")
        pipeline.free_all = lambda: None
        pipeline.encode_text = lambda path, prompt, items: calls.append(("text", prompt, len(items))) or "cond"
        pipeline.encode_references = lambda *a: calls.append(("refs",)) or "refs"
        pipeline.encode_first_frame = lambda *a: calls.append(("first",)) or "first"
        with mock.patch.dict(sys.modules, {"easy_magi2_rh.engine.pipeline": pipeline}), \
                mock.patch.object(load("engine"), "pipeline", pipeline, create=True), \
                mock.patch.object(tiering, "LAYERS", 4), mock.patch.object(nodes, "make_model", lambda engine: "model"):
            loaded = self.load_engine()
            linked = nodes.FeiHouEasyMAGI2RHMedia().collect("", True, image_1=torch.rand(1, 64, 64, 3), image_2=torch.rand(1, 64, 64, 3))[0]

            def run(mode=nodes.MODE_AUTO, seed=1, media=None, prompt="海边"):
                calls.clear()
                result, context = nodes.FeiHouEasyMAGI2RH().generate(loaded, prompt, mode, "16:9", "352P（最快）", 5.0, "12.5", seed, media)
                self.assertEqual((result, context["seed"], context["fps"], context["grid"]), ("model", seed, 12.5, (17, 22, 40)))
                return [c[0] for c in calls]

            self.assertEqual(run(), ["text"])
            self.assertEqual(run(seed=2), [])  # 只改种子：不重新编码
            self.assertEqual(run(media=linked, prompt="@Image2 在跑"), ["text", "refs"])
            self.assertEqual(calls[0][1:], ("figure_2 在跑", 2))
            self.assertTrue(all(i.path == "" for i in linked["items"]))  # 不改动媒体节点缓存的素材
            self.assertEqual(run(nodes.MODE_FIRST, media=linked), ["text", "refs", "first"])

    def test_lora_node(self):
        folder = self.root / "models" / "loras"
        folder.mkdir(parents=True)
        torch.manual_seed(0)
        path = tiny_model(self.root / "tiny")
        for name in ("a_h3.safetensors", "magi2_fast.safetensors"):
            tiny_lora(folder / name)
        engine, node = {"model": path, "options": {}}, nodes.FeiHouEasyMAGI2RHLora()
        with mock.patch.object(tiering, "LAYERS", 4), mock.patch.object(model.Shape, "__init__", lambda s: object.__setattr__(s, "hidden", 512)):
            once = node.add(engine, "magi2_fast.safetensors", 1.0)[0]
            twice = node.add(once, "a_h3.safetensors", 0.5)[0]
        self.assertEqual([(p.name, s) for p, s in twice["loras"]], [("magi2_fast.safetensors", 1.0), ("a_h3.safetensors", 0.5)])
        self.assertEqual(len(once["loras"]), 1)
        self.assertNotIn("loras", engine)  # 不改动加载器缓存的那份
        self.assertIs(node.add(engine, "没有.safetensors", 0)[0], engine)
        self.assertIs(node.add(engine, "none", 1.0)[0], engine)

    def test_workflow_matches_nodes(self):
        files = sorted((ROOT / "workflow").glob("*.json"))
        self.assertEqual(len(files), 4)  # 一遍、两遍，各有中文版和英文版
        flows = [json.loads(p.read_text(encoding="utf-8")) for p in files]
        for flow in flows:
            for node in flow["nodes"]:
                cls = nodes.NODE_CLASS_MAPPINGS.get(node["type"])
                if cls is None:
                    continue
                groups = cls.INPUT_TYPES()
                widgets = [(n, spec) for g in groups.values() for n, spec in g.items()
                           if isinstance(spec[0], list) or spec[0] in ("STRING", "FLOAT", "INT", "BOOLEAN")]
                values = list(node.get("widgets_values") or [])
                for name, spec in widgets:
                    value = values.pop(0)
                    if isinstance(spec[0], list) and name in ("tier_mode", "mode", "aspect", "resolution", "fps"):
                        self.assertIn(value, spec[0], name)
                    if len(spec) > 1 and spec[1].get("control_after_generate"):
                        values.pop(0)
                self.assertEqual(values, [])
        # 两个版本只有文字不同：节点、位置、连线和参数一致
        shape = [(f["links"], [(n["id"], n["type"], n["pos"], n["size"], n["mode"],
                               None if n["type"] in ("Note", "MarkdownNote", "FeiHouEasyMAGI2RH") else n.get("widgets_values"))
                              for n in f["nodes"]]) for f in flows]
        for a, b in ((x, y) for i, x in enumerate(shape) for y in shape[i + 1 :] if len(x[1]) == len(y[1])):
            self.assertEqual(a, b)
        self.assertEqual(sorted(len(nodes_) for _, nodes_ in shape), [17, 17, 20, 20])
        # LoRA 默认略过，步数是官方的 16
        for flow in flows:
            by_type = {n["type"]: n for n in flow["nodes"]}
            self.assertEqual(by_type["FeiHouEasyMAGI2RHLora"]["mode"], 4)
            plans = [n["widgets_values"] for n in flow["nodes"] if n["type"] == "BasicScheduler"]
            self.assertEqual(plans, [["simple", 16, 1], ["simple", 5, 0.3]][: 2 if "FeiHouEasyMAGI2RHSecond" in by_type else 1])
            self.assertEqual(by_type["ModelAttentionBackend"]["widgets_values"], ["comfy kitchen attention"])
            self.assertIn("VHS_VideoCombine", by_type)  # 平台按它识别成片
            self.assertEqual(by_type["FeiHouEasyMAGI2RHLoader"]["widgets_values"][:4],
                             [assets.KINDS[k][2] for k in ("model", "text_encoder", "video_vae", "audio_vae")])
        # 不带本机路径和上传过的素材
        for path in files:
            text = path.read_text(encoding="utf-8")
            self.assertNotRegex(text, r"[A-Za-z]:\\\\|fullpath")
            self.assertNotRegex(text, r"FeiHouEasyMAGI2(?!RH)|FEIHOU_MAGI2_(?!RH)")  # 没有混进标准版的节点

    def test_everything_has_an_explanation(self):
        for key, cls in nodes.NODE_CLASS_MAPPINGS.items():
            self.assertEqual(len(cls.OUTPUT_TOOLTIPS), len(cls.RETURN_TYPES), key)
            for name, spec in ((n, s) for g in cls.INPUT_TYPES().values() for n, s in g.items()):
                if name != "media_json":  # 面板用的隐藏数据
                    self.assertTrue(len(spec) > 1 and spec[1].get("tooltip"), f"{key}.{name}")

    def test_separate_from_standard_edition(self):
        self.assertTrue(all(k.startswith("FeiHouEasyMAGI2RH") for k in nodes.NODE_CLASS_MAPPINGS))
        self.assertTrue(all(v.endswith("· RH") for v in nodes.NODE_DISPLAY_NAME_MAPPINGS.values()))
        self.assertEqual(json.loads((ROOT / "rh_config.json").read_text(encoding="utf-8"))["enable"], True)
        script = (ROOT / "web" / "feihou_easy_magi2_rh.js").read_text(encoding="utf-8")
        declared = script[script.index("nodes: ["):script.index("// RH change --end--")]
        self.assertEqual({k for k in nodes.NODE_CLASS_MAPPINGS if f'"{k}"' in declared}, set(nodes.NODE_CLASS_MAPPINGS))
        self.assertNotRegex(script, r'"FeiHouEasyMAGI2(?!RH)|fh-m2-|/feihou_magi2')

    def test_chinese_names_match_inputs(self):
        names = json.loads((ROOT / "locales" / "zh" / "nodeDefs.json").read_text(encoding="utf-8"))
        self.assertEqual(set(names), set(nodes.NODE_CLASS_MAPPINGS))
        for key, item in names.items():
            inputs = {n for g in nodes.NODE_CLASS_MAPPINGS[key].INPUT_TYPES().values() for n in g}
            self.assertEqual(set(item["inputs"]) - inputs, set())
            self.assertEqual(item["display_name"], nodes.NODE_DISPLAY_NAME_MAPPINGS[key])


# --------------------------------------------------------------------------- 接 ComfyUI 原版节点


def comfy_root():
    """ComfyUI 的位置：环境变量 COMFYUI_PATH，或者本文件夹就在 custom_nodes 里。"""
    for path in (os.environ.get("COMFYUI_PATH"), ROOT.parent.parent):
        if path and (Path(path) / "comfy" / "samplers.py").is_file():
            return Path(path).resolve()
    return None


@unittest.skipUnless(comfy_root(), "找不到 ComfyUI；设置 COMFYUI_PATH 后再跑")
class Native(Folder):
    """缩小版模型接上原版的 shift、调度器、采样器和注意力节点，跑在 CPU 上。"""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(comfy_root()))
        arguments, sys.argv = sys.argv, sys.argv[:1] + ["--cpu"]
        import comfy.options

        comfy.options.enable_args_parsing()
        import comfy.cli_args  # noqa: F401

        sys.argv = arguments
        cls.native = load("engine.native")

    def setUp(self):
        super().setUp()
        torch.manual_seed(0)
        self.path, self.plans = tiny_model(self.root / "tiny"), []
        plan = types.SimpleNamespace(tiers=["disk", "vram", "ram", "disk"], budget=(4, 64, 4096), pinned_limit=0)
        self.model = self.native.make_model(self.path, lambda tokens: self.plans.append(tokens) or plan, 4, SHAPE)
        self.refs = sequence.References([torch.randn(5, 64)], [torch.randn(48, 1, 2, 3)], [], [-1])
        self.text, self.first = torch.randn(6, 32), torch.randn(48, 1, 2, 4)

    def run_nodes(self, patched=None, first=None, steps=3, sampler="euler", sigmas=None, latent=None):
        """和工作流里同样的接法，返回 (画面, 声音) latent、采样器收到的噪波和 sigma。"""
        from comfy_extras import nodes_custom_sampler as custom

        patched = patched or self.model
        positive = [[self.text[None], {"magi2": {"fps": 12.5, "refs": self.refs}}]]
        latent = latent or self.native.make_latent((3, 2, 4), 9, first)
        noise = custom.Noise_RandomNoise(7)
        if sigmas is None:
            sigmas = custom.BasicScheduler.execute(patched, "simple", steps, 1.0)[0]
        guider = custom.BasicGuider.execute(patched, positive)[0]
        with torch.inference_mode():
            out = custom.SamplerCustomAdvanced.execute(noise, guider, custom.KSamplerSelect.execute(sampler)[0], sigmas, latent)[0]
        return [x[0] for x in out["samples"].unbind()], [x[0] for x in noise.generate_noise(latent).unbind()], sigmas

    def expected(self, noise, video_ts, first=None, shifts=(7.0, 3.0)):
        ratio = shifts[0] / shifts[1]
        weights = store.Store(self.path, ["disk"] * 4, "cpu")
        try:
            weights.load()
            tokens = sequence.Sequence((3, 2, 4), 12.5, 9, self.text, self.refs, "cpu")
            weights.begin(len(video_ts) - 1)
            video, audio = euler(model.Transformer(weights, SHAPE, model.Budget(4, 64, 4096)), tokens, noise[0], noise[1].T, first,
                                 video_ts, video_ts / (video_ts + ratio * (1 - video_ts)))
        finally:
            weights.close()
        import comfy.latent_formats

        return comfy.latent_formats.Wan22().process_out(video[None])[0], audio.T

    def same(self, got, want, limit=1e-4):
        for name, a, b in zip(("画面", "声音"), got, want):
            self.assertLessEqual(float((a - b).norm() / b.norm()), limit, name)

    @contextlib.contextmanager
    def smooth(self):
        """多步核对用的平滑网络。随机小模型的专家选择会跳变，百万分之一的舍入差几步就能放大到 10%。"""
        def forward(network, x, text, coords, modality, time_features, tick=lambda layer: None):
            for i in range(4):
                with network.store.layer(i):
                    tick(i)
            return torch.tanh(x.roll(1, 1) * 0.7 + time_features[:, :1]) + 0.3 * x + 0.1 * modality[:, None]

        with mock.patch.object(model.Transformer, "forward", forward):
            yield

    def test_one_step_is_identical(self):
        for first in (None, self.first):
            got, noise, sigmas = self.run_nodes(first=first, steps=1)
            self.same(got, self.expected(noise, sigmas, first), 1e-6)
        self.assertEqual(self.plans, [3 * 2 * 4 + 9 + 6 + 5 + 6] * 2)
        self.assertIsNone(self.model.model.diffusion_model._store)  # 采样完就释放

    def test_matches_the_official_schedule(self):
        with self.smooth():
            for first in (None, self.first):
                got, noise, sigmas = self.run_nodes(first=first, steps=16)
                self.assertLess(float((sigmas - shifted(16, 7.0)).abs().max()), 0.002)
                want = self.expected(noise, sigmas, first)
                self.same(got, want)
                if first is not None:
                    self.assertLess(float((got[0][:, :1] - want[0][:, :1]).abs().max()), 1e-4)

    def test_second_pass(self):
        """二次采样：画面放大后再细化，声音和首帧保持不变，分层计划按新的尺寸重做。"""
        from comfy_extras.nodes_custom_sampler import BasicScheduler

        pipeline, video_vae = load("engine.pipeline"), load("engine.video_vae")

        class Codec:  # 每格 16x16 像素、每 4 帧一格的假 VAE
            def decode(self, x):
                return (x[:, :3].repeat_interleave(16, 3).repeat_interleave(16, 4).repeat_interleave(4, 2)[:, :, 3:] * 0.1 + 0.5).movedim(1, -1)

            def encode(self, x):
                assert x.min() >= 0 and x.max() <= 1
                return x[::4, 8::16, 8::16].movedim(-1, 0).repeat(16, 1, 1, 1)[None]

        class Vae:
            def __init__(self, path):
                self.vae = Codec()

            def encode(self, frames):
                return torch.full((48, 1, frames.shape[1] // 16, frames.shape[2] // 16), 0.25)

        for first in (None, self.first):
            with self.subTest(first=first is not None), mock.patch.object(video_vae, "VideoVAE", Vae), \
                    mock.patch.object(load("engine.references"), "first_frame", lambda path, w, h: np.zeros((1, h, w, 3), np.uint8)):
                self.plans.clear()
                small = [x[None] for x in self.run_nodes(first=first)[0]]
                nested = self.native.comfy.nested_tensor.NestedTensor(small)
                latent = pipeline.enlarge(nested, 1.5, "首帧.png" if first is not None else None, "vae")
                self.assertEqual([tuple(x.shape) for x in latent["samples"].unbind()], [(1, 48, 3, 4, 6), (1, 64, 9)])
                before = [x[0].clone() for x in latent["samples"].unbind()]
                sigmas = BasicScheduler.execute(self.model, "simple", 3, 0.3)[0]
                self.assertEqual(len(sigmas), 4)
                video, audio = self.run_nodes(latent=latent, sigmas=sigmas)[0]
                self.assertTrue(torch.isfinite(video).all() and not torch.allclose(video, before[0], atol=1e-2))
                self.assertLess(float((audio - small[1][0]).abs().max()), 1e-4)
                if first is not None:
                    self.assertLess(float((video[:, :1] - before[0][:, :1]).abs().max()), 1e-4)
                self.assertEqual(self.plans[1] - self.plans[0], 3 * (4 * 6 - 2 * 4))
        with self.assertRaisesRegex(ValueError, "第一遍"):
            pipeline.enlarge(small[0], 1.5, None, "vae")

    def test_shift_node(self):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift

        patched = MiniMaxH3SigmaShift.execute(self.model, 5.0, 2.0)[0]
        with self.smooth():
            got, noise, sigmas = self.run_nodes(patched, steps=8)
            self.assertLess(float((sigmas - shifted(8, 5.0)).abs().max()), 0.002)
            self.same(got, self.expected(noise, sigmas, shifts=(5.0, 2.0)))

    def test_other_samplers(self):
        for name in ("heun", "res_multistep", "dpmpp_2m"):  # heun 每步算两遍
            with self.subTest(name):
                got = self.run_nodes(sampler=name)[0]
                self.assertTrue(all(torch.isfinite(x).all() and x.std() > 0 for x in got))

    def test_attention_override(self):
        from comfy_extras.nodes_model_advanced import ModelAttentionBackend

        plain = self.run_nodes(steps=1)[0]
        same = self.run_nodes(ModelAttentionBackend.execute(self.model, "pytorch attention")[0], steps=1)[0]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(plain, same)))
        seen, patched = [], self.model.clone()

        def override(func, q, k, v, heads, **options):
            seen.append((options["transformer_options"]["block_index"], heads, q.shape[1]))
            return func(q, k, v, heads, **options)

        patched.model_options["transformer_options"]["optimized_attention_override"] = override
        again = self.run_nodes(patched, steps=1)[0]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(plain, again)))
        self.assertEqual({i for i, _, _ in seen}, {0, 1, 2, 3})
        self.assertTrue(all(heads == per_group for _, heads, per_group in seen))

    def test_int8_attention_is_used_when_available(self):
        """没接注意力节点，或接了并选 comfy kitchen：走 INT8；选 pytorch 或别的加速节点：听节点的。"""
        from comfy.ldm.modules import attention as comfy_attention

        seen = []

        def int8(q, k, v, heads, mask=None, **options):
            seen.append(q.shape[-1])
            return comfy_attention.attention_pytorch(q, k, v, heads, mask=mask, **options)

        int8.container_function = lambda *args, **options: None
        plain = self.run_nodes(steps=1)[0]
        with mock.patch.object(self.native, "_int8", lambda: int8):
            for chosen, expected in ((None, True), (int8, True), (comfy_attention.attention_pytorch, False)):
                with self.subTest(chosen=getattr(chosen, "__name__", None)):
                    seen.clear()
                    patched = self.model.clone()
                    if chosen is not None:
                        patched.set_model_optimized_attention(chosen)
                    got = self.run_nodes(patched, steps=1)[0]
                    self.assertEqual(set(seen), {128} if expected else set())
                    # 随机小模型会把舍入放大到 10%，数值是否一致由 Engine.test_attention_sinks_as_bias 核对
                    self.assertTrue(all(torch.isfinite(x).all() for x in got))
                    self.assertEqual(all(torch.equal(a, b) for a, b in zip(plain, got)), not expected)

    def test_replacing_one_layer(self):
        seen, patched = [], self.model.clone()
        original = self.model.model.diffusion_model.blocks[2].attn.forward

        def forward(x, rope, sizes, weights, transformer_options=None):
            seen.append(sorted(weights))
            return original(x, rope, sizes, weights, transformer_options)

        patched.add_object_patch("diffusion_model.blocks.2.attn.forward", forward)
        self.run_nodes(patched, steps=2)
        self.assertEqual(len(seen), 2)
        self.assertLessEqual({"qkv", "proj", "sinks"}, set(seen[0]))
        self.run_nodes(steps=1)  # 没打补丁的那份不受影响
        self.assertEqual(len(seen), 2)

    def test_lora_through_the_sampler(self):
        file = tiny_lora(self.root / "a.safetensors")
        plan = types.SimpleNamespace(tiers=["disk"] * 4, budget=(4, 64, 4096), pinned_limit=0)
        made = [self.native.make_model(self.path, lambda tokens: plan, 4, SHAPE, loras=[(file, s)]) for s in (0.0, 1.0)]
        plain, off, on = (self.run_nodes(m, steps=1)[0] for m in (self.model, *made))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(plain, off)))
        self.assertFalse(torch.allclose(plain[0], on[0], atol=1e-3))

    def test_stopping_releases_everything(self):
        patched = self.model.clone()

        def broken(*_, **__):
            raise RuntimeError("停")

        patched.model_options["transformer_options"]["optimized_attention_override"] = broken
        with self.assertRaisesRegex(RuntimeError, "停"):
            self.run_nodes(patched)
        self.assertIsNone(self.model.model.diffusion_model._store)
        self.run_nodes(steps=1)

    def test_wrong_wiring_is_explained(self):
        from comfy_extras import nodes_custom_sampler as custom

        guider = custom.BasicGuider.execute(self.model, [[self.text[None], {}]])[0]
        with self.assertRaisesRegex(ValueError, "positive"):
            custom.SamplerCustomAdvanced.execute(custom.Noise_RandomNoise(1), guider, custom.KSamplerSelect.execute("euler")[0],
                                                 torch.tensor([1.0, 0.0]), self.native.make_latent((3, 2, 4), 9, None))


if __name__ == "__main__":
    unittest.main()
