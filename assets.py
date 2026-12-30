"""RunningHub 的模型加载规则。

- 主模型和 LoRA：下拉框是空的，点开后由平台弹出资源选择窗口，节点只收到一个文件名。
- 不遍历模型目录（平台的模型盘是网络盘，遍历很慢），只用 folder_paths 查名字、取路径；
  平台在取路径时把文件准备好。
"""

from __future__ import annotations

import os
from pathlib import Path

from .engine import audio_vae, checkpoint

NONE = "none"
STATS = Path(__file__).resolve().parent / "magi2_stats" / "audio_latent_stats.safetensors"

# 种类：(中文名, folder_paths 里的目录名, RH 上的默认文件名, 名字里带哪些词的排前面)
KINDS = {
    "model": ("MAGI-2 主模型", "diffusion_models", "magi2_w4a8_convrot.safetensors", ()),
    "lora": ("MAGI-2 LoRA", "loras", NONE, ()),
    "text_encoder": ("Qwen3.5-27B 文字编码器", "text_encoders", "qwen3.5_27b_nvfp4_awq.safetensors", ("qwen3.5_27b", "qwen35_27b")),
    "video_vae": ("Wan2.2 视频 VAE", "vae", "wan2.2_vae.safetensors", ("wan2.2_vae", "wan2_2_vae")),
    "audio_vae": ("εar-VAE 音频 VAE", "vae", "magi2_ear_vae_44k.safetensors", ("ear_vae",)),
}


def picker(resource: str) -> tuple:
    """由平台弹窗选择的模型。``resource``：UNET 或 LORA。"""
    return [], {"default": NONE, "rh_resource_model_picker": resource}


def choices(kind: str) -> tuple:
    """文字编码器和 VAE：平台把公共文件直接列在目录里，照常用下拉框。"""
    import folder_paths  # type: ignore

    _, folder, standard, words = KINDS[kind]
    try:
        names = list(folder_paths.get_filename_list(folder))
    except Exception as exc:
        print(f"[Easy MAGI-2 RH] 读取 {folder} 列表失败：{exc}")
        names = []
    names.sort(key=lambda n: (os.path.basename(n) != standard, not any(w in n.lower() for w in words), n.lower()))
    names = names or [standard]
    return names, {"default": names[0]}


def is_none(name) -> bool:
    return str(name or "").strip().lower() in ("", NONE)


def resolve(kind: str, name: str) -> Path:
    import folder_paths  # type: ignore

    label, folder, standard, _ = KINDS[kind]
    if is_none(name):
        raise ValueError(f"还没有选{label}。请点开这一项，在弹出的资源窗口里搜索 magi2 后选择，例如 {standard}")
    try:
        path = folder_paths.get_full_path_or_raise(folder, str(name))
    except FileNotFoundError:
        path = None
    if not path:
        raise FileNotFoundError(f"找不到{label}：{name}。请重新选择，确认它还在 RunningHub 的模型库里")
    return Path(path)


def main_model(path: Path) -> checkpoint.Model:
    """RH 一次只能选一个文件，所以必须是完整的模型。"""
    have = checkpoint.contents(path)
    if not have.experts and not have.backbone:
        raise ValueError(f"{path.name} 不是 MAGI-2 主模型，请重新选择，例如 {KINDS['model'][2]}")
    if not have.experts or not have.backbone or have.base:
        raise ValueError(f"{path.name} 只是模型的一部分，RH 版需要完整的单个文件，例如 {KINDS['model'][2]}")
    return checkpoint.Model(((path, "all"),))


def check_audio_vae(path: Path) -> None:
    """声音要到最后才解码，选错文件会白跑一场，所以加载时就检查。"""
    try:
        audio_vae.read(path, mmap=True)
    except Exception as exc:
        raise ValueError(f"{Path(path).name} 不是 MAGI-2 用的音频 VAE（RH 上叫 {KINDS['audio_vae'][2]}）：{exc}") from exc
