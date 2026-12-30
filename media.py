"""素材面板数据：读取卡片、截取片段、把 @Image1 这类引用换成 MAGI-2 的编号。

RunningHub 的编辑和执行不在同一台机器上：素材一律用 folder_paths 的 annotated 接口取，平台会在这时把文件同步过来；
不能自己拼 input 目录再判断文件在不在。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

LIMITS = {"image": 9, "video": 3, "audio": 3}
NAMES = {"image": "图片", "video": "视频", "audio": "音频"}
TAGS = {"image": "Image", "video": "Video", "audio": "Audio"}
_MODEL_LABEL = {"image": "figure", "video": "video", "audio": "audio"}
CLIP_MIN, CLIP_MAX, TOTAL_MAX, SLACK = 2.0, 30.0, 60.0, 0.1
FRAME_RATE = 24  # 接入 IMAGE 帧序列时的帧率


@dataclass
class MediaItem:
    kind: str
    slot: int
    path: str = ""  # 面板上传的文件
    value: object = None  # 从左边接口连进来的 IMAGE / VIDEO / AUDIO
    sound: object = None  # 接入的视频另外接的音轨（AUDIO）
    start: float = 0.0
    end: float = 0.0  # 0 表示到结尾
    seconds: float = 0.0
    has_audio: bool = False

    @property
    def label(self) -> str:
        return f"{NAMES[self.kind]}{self.slot}（@{TAGS[self.kind]}{self.slot}）"


def _clock(text: str) -> float:
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3 or not all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts):
        raise ValueError(text)
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return seconds


def parse_trim(text: str) -> tuple[float, float]:
    """"00:03-00:08" → (3, 8)；空白或 00:00-00:00 表示用整段。"""
    text = str(text or "").strip().replace("：", ":").replace("－", "-").replace("—", "-")
    if not text:
        return 0.0, 0.0
    try:
        start, end = (_clock(p) for p in text.split("-", 1))
    except ValueError:
        raise ValueError(f"截取范围写法不对：{text}（应为 分:秒-分:秒，例如 00:03-00:08）") from None
    if end and end <= start:
        raise ValueError(f"截取范围的结束时间必须晚于开始时间：{text}")
    return start, end


def _annotated(record: dict) -> str:
    """上传记录 -> ComfyUI 的素材名（``子目录/文件名``，output、temp 里的带后缀），只允许素材目录里的相对路径。"""
    storage = str(record.get("storage") or "input")
    if storage not in ("input", "output", "temp"):
        raise ValueError(f"未知的素材位置：{storage}")
    parts = [p for key in ("subfolder", "filename") for p in str(record.get(key) or "").replace("\\", "/").split("/")]
    if str(record.get("filename") or "").startswith("/") or ".." in parts or any(":" in p for p in parts):
        raise ValueError("素材路径不在 ComfyUI 的素材目录里")
    name = "/".join(p for p in parts if p not in ("", "."))
    if not name:
        raise ValueError("素材卡片里没有文件名，请重新上传")
    # 文件名本身以 [output] 这类字样结尾时，也要写明是 input
    return f"{name} [{storage}]" if storage != "input" or name.endswith("]") else name


def _fetch(record: dict) -> str | None:
    """取得素材在本机的路径；平台在 exists_annotated_filepath 里把文件同步过来。"""
    import folder_paths  # type: ignore

    name = _annotated(record)
    return folder_paths.get_annotated_filepath(name) if folder_paths.exists_annotated_filepath(name) else None


def _records(media_json: str) -> list[dict]:
    text = str(media_json or "").strip()
    if not text:
        return []
    try:
        records = json.loads(text)["items"]
        assert isinstance(records, list) and all(isinstance(r, dict) for r in records)
    except (ValueError, KeyError, TypeError, AssertionError):
        raise ValueError("素材面板的数据损坏了，请清空卡片后重新上传") from None
    return records


def parse_gallery(media_json: str) -> list[MediaItem]:
    items, seen = [], set()
    for record in _records(media_json):
        kind, slot = str(record.get("type")), int(record.get("slot") or 0)
        if kind not in LIMITS or not 1 <= slot <= LIMITS[kind] or (kind, slot) in seen:
            raise ValueError(f"素材卡片编号不正确：{kind} {slot}")
        seen.add((kind, slot))
        item = MediaItem(kind, slot)
        path = _fetch(record)
        if not path:
            raise FileNotFoundError(f"{item.label} 的文件不见了：{record.get('filename')}，请重新上传")
        item.path = path
        if kind != "image":
            try:
                item.start, item.end = parse_trim(record.get("trim", ""))
            except ValueError as exc:
                raise ValueError(f"{item.label}：{exc}") from None
        items.append(item)
    return items


def linked_items(sockets: dict) -> list[MediaItem]:
    """媒体节点左边的接口（image_1、video_1、video_1_audio、audio_1…）-> 素材。编号按接口固定，前面空着也不顺延。"""
    items = []
    for kind, limit in LIMITS.items():
        for slot in range(1, limit + 1):
            value, sound = sockets.get(f"{kind}_{slot}"), sockets.get(f"{kind}_{slot}_audio")
            if value is not None:
                items.append(MediaItem(kind, slot, value=value, sound=sound))
            elif sound is not None:
                raise ValueError(f"接了 {kind}_{slot}_audio，但 {kind}_{slot} 没有接视频")
    return items


def merge(gallery: list[MediaItem], linked: list[MediaItem]) -> list[MediaItem]:
    """同一张卡片两边都有时用连线的；最后按 图片 → 视频 → 音频、编号从小到大排。"""
    cards = {(i.kind, i.slot): i for i in gallery}
    cards.update({(i.kind, i.slot): i for i in linked})
    order = list(LIMITS)
    return sorted(cards.values(), key=lambda i: (order.index(i.kind), i.slot))


def signature(media_json: str):
    """文件内容变了（同名覆盖）也要重新执行。这里只看本机已有的文件，不触发平台下载；还没同步过来就返回 nan（总是执行）。"""
    import folder_paths  # type: ignore

    parts = []
    try:
        for record in _records(media_json):
            path = folder_paths.get_annotated_filepath(_annotated(record))
            stat = os.stat(path)
            parts.append((record.get("type"), record.get("slot"), record.get("trim", ""), path, stat.st_size, stat.st_mtime_ns))
    except Exception:
        return float("nan")
    return json.dumps(parts)


# --------------------------------------------------------------------------- 引用编号

_MENTION = re.compile(
    r"(?<![A-Za-z0-9_.@])@(image|figure|图片|图像|图|video|视频|audio|音频|声音)\s?(\d+)", re.IGNORECASE
)
_ALIASES = {"image": "image", "figure": "image", "图片": "image", "图像": "image", "图": "image",
            "video": "video", "视频": "video", "audio": "audio", "音频": "audio", "声音": "audio"}


def map_mentions(prompt: str, references: list[MediaItem], first_frame: MediaItem | None = None) -> str:
    """把卡片编号换成 MAGI-2 的编号。

    MAGI-2 按同类素材的先后顺序编号（figure_1、figure_2…），空卡片不占号：只填了
    1 号和 3 号图片时，@Image3 对应 figure_2。
    """
    numbers: dict[tuple[str, int], int] = {}
    for kind in LIMITS:
        for index, item in enumerate((i for i in references if i.kind == kind), 1):
            numbers[(kind, item.slot)] = index
    chinese = bool(re.search(r"[\u4e00-\u9fff]", prompt))

    def swap(match: re.Match) -> str:
        kind, slot = _ALIASES[match[1].lower()], int(match[2])
        if (kind, slot) in numbers:
            label = f"{_MODEL_LABEL[kind]}_{numbers[(kind, slot)]}"
            # 后面紧跟英文字母或数字时补空格，免得粘成一个词
            following = match.string[match.end():match.end() + 1]
            return label + (" " if following.isascii() and (following.isalnum() or following == "_") else "")
        if first_frame is not None and (kind, slot) == ("image", first_frame.slot):
            return "首帧画面" if chinese else "the first frame"
        raise ValueError(f"提示词里写了 {match[0]}，但{NAMES[kind]} {slot} 号卡片没有素材（或当前模式不使用它）")

    return _MENTION.sub(swap, prompt)


# --------------------------------------------------------------------------- 文件准备


def _probe(path: str) -> tuple[float, bool]:
    """(秒数, 有没有声音)。"""
    import av

    with av.open(path) as container:
        seconds = float(container.duration or 0) / 1_000_000
        if not seconds:
            seconds = max((float(s.duration * s.time_base) for s in container.streams if s.duration), default=0.0)
        return seconds, bool(container.streams.audio)


def _cache_dir() -> Path:
    try:
        import folder_paths  # type: ignore

        root = Path(folder_paths.get_temp_directory())
    except Exception:
        root = Path(tempfile.gettempdir())
    folder = root / "feihou_magi2_rh_media"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _cut(item: MediaItem, seconds: float) -> str:
    """把选中的一段另存为临时文件，同一段只切一次；原文件不动。"""
    import imageio_ffmpeg

    stat = os.stat(item.path)
    key = f"{item.path}|{stat.st_size}|{stat.st_mtime_ns}|{item.start}|{seconds}|{item.kind}"
    suffix = ".mp4" if item.kind == "video" else ".wav"
    out = _cache_dir() / (hashlib.sha256(key.encode()).hexdigest()[:20] + suffix)
    if out.is_file():
        return str(out)
    codec = (
        ["-map", "0:V:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
         "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:a", "aac", "-b:a", "256k"]
        if item.kind == "video"
        else ["-map", "0:a:0", "-vn", "-c:a", "pcm_s16le"]
    )
    part = out.with_name(out.stem + ".part" + suffix)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{item.start:.3f}", "-i", item.path, "-t", f"{seconds:.3f}", *codec, str(part),
    ]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode or not part.is_file():
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{item.label} 截取失败：{result.stderr.strip()[-300:]}")
    os.replace(part, out)
    return str(out)


def _keep(data: bytes, suffix: str) -> str:
    """连线进来的素材存成临时文件；按内容命名，同样的内容不重复编码。"""
    out = _cache_dir() / (hashlib.sha256(data).hexdigest()[:20] + suffix)
    if not out.is_file():
        part = out.with_name(out.stem + ".part" + suffix)
        part.write_bytes(data)
        os.replace(part, out)
    return str(out)


def _save_value(item: MediaItem) -> str:
    buffer = io.BytesIO()
    if item.kind == "image":
        from PIL import Image

        pixels = item.value[0] if item.value.ndim == 4 else item.value
        Image.fromarray((pixels[..., :3].float().clamp(0, 1) * 255).round().byte().cpu().numpy()).save(buffer, "PNG")
        return _keep(buffer.getvalue(), ".png")
    if item.kind == "video":
        if hasattr(item.value, "save_to"):
            item.value.save_to(buffer)
            path = _keep(buffer.getvalue(), ".mp4")
        elif getattr(item.value, "ndim", 0) == 4:
            path = _encode_frames(item)
        else:
            raise ValueError(f"{item.label} 需要连接 VIDEO，或 IMAGE 帧序列")
        return _add_sound(item, path) if item.sound is not None else path
    return _keep(_wav(item.value), ".wav")


def _wav(audio: dict) -> bytes:
    buffer, data = io.BytesIO(), audio["waveform"]
    data = (data[0] if data.ndim == 3 else data).float().clamp(-1, 1).cpu()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(data.shape[0])
        out.setsampwidth(2)
        out.setframerate(int(audio["sample_rate"]))
        out.writeframes((data.T * 32767).round().short().contiguous().numpy().tobytes())
    return buffer.getvalue()


def _run_ffmpeg(item: MediaItem, out: Path, *args, feed=()) -> None:
    import imageio_ffmpeg

    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", *map(str, args), str(out)]
    with tempfile.TemporaryFile() as errors:  # 不用管道收错误信息，免得两头互相等
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            for block in feed:
                process.stdin.write(block)
            process.stdin.close()
        except OSError:
            pass  # ffmpeg 提前退出，原因在 errors 里
        if process.wait():
            errors.seek(0)
            raise RuntimeError(f"{item.label} 处理失败：{errors.read().decode(errors='replace').strip()[-300:]}")


def _encode_frames(item: MediaItem) -> str:
    """IMAGE 帧序列（例如 VHS 加载视频的输出）存成视频，按 24 帧/秒，和 Easy H3 一致。"""
    frames = item.value
    height, width = frames.shape[1:3]
    blocks = ((frames[i : i + 16, ..., :3].float().clamp(0, 1) * 255).round().byte().cpu().contiguous().numpy().tobytes()
              for i in range(0, len(frames), 16))
    with tempfile.TemporaryDirectory(dir=_cache_dir()) as folder:
        out = Path(folder) / "frames.mp4"
        _run_ffmpeg(item, out, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", FRAME_RATE, "-i", "pipe:0",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", 12, "-pix_fmt", "yuv420p",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", feed=blocks)
        return _keep(out.read_bytes(), ".mp4")


def _add_sound(item: MediaItem, path: str) -> str:
    """用另外接的音轨替换视频自带的声音，长度以画面为准。"""
    with tempfile.TemporaryDirectory(dir=_cache_dir()) as folder:
        track, out = Path(folder) / "track.wav", Path(folder) / "muxed.mp4"
        track.write_bytes(_wav(item.sound))
        _run_ffmpeg(item, out, "-i", path, "-i", track, "-map", "0:V:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "256k", "-t", f"{_probe(path)[0]:.3f}")
        return _keep(out.read_bytes(), ".mp4")


def prepare(items: list[MediaItem]) -> list[MediaItem]:
    """把素材落成文件、按截取范围切好，并检查时长。"""
    for item in items:
        if item.value is not None:
            item.path, item.value, item.sound = _save_value(item), None, None
        if item.kind == "image":
            continue
        try:
            length, item.has_audio = _probe(item.path)
        except Exception as exc:
            raise ValueError(f"{item.label} 打不开：{exc}") from exc
        if item.kind == "audio" and not item.has_audio:
            raise ValueError(f"{item.label} 里没有声音")
        if length and item.start >= length:
            raise ValueError(f"{item.label} 的截取起点超出了素材长度（{length:.1f} 秒）")
        end = min(item.end or length, length) if length else item.end
        item.seconds = end - item.start
        if not CLIP_MIN - SLACK <= item.seconds <= CLIP_MAX + SLACK:
            raise ValueError(f"{item.label} 用到的长度是 {item.seconds:.1f} 秒，MAGI-2 只接受 2–30 秒，请调整截取范围")
        if item.start or (item.end and item.end < length - 0.02):
            item.path = _cut(item, item.seconds)
            item.start = item.end = 0.0
    for kind in ("video", "audio"):
        total = sum(i.seconds for i in items if i.kind == kind)
        if total > TOTAL_MAX + SLACK * 3:
            raise ValueError(f"参考{NAMES[kind]}加起来 {total:.1f} 秒，MAGI-2 最多接受 60 秒，请截短")
    return items
