from __future__ import annotations

import argparse
import colorsys
import json
import math
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"


@dataclass(frozen=True)
class LyricCue:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Palette:
    colors: list[tuple[int, int, int]]
    dark: tuple[int, int, int]
    accent: tuple[int, int, int]
    secondary: tuple[int, int, int]


def run(cmd: list[str], *, cwd: Path = ROOT, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("$ " + " ".join(str(part) for part in cmd))
    result = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if check and result.returncode != 0:
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed with exit code {result.returncode}")
    return result


def require_tool(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"Required tool not found on PATH: {name}")


def ffprobe_duration(path: Path) -> float:
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
    )
    return float(result.stdout.strip())


def ffprobe_sample_rate(path: Path) -> int:
    result = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
    )
    return int(result.stdout.strip())


def atempo_filters(factor: float) -> list[str]:
    filters: list[str] = []
    remaining = factor
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    if abs(remaining - 1.0) > 0.001:
        filters.append(f"atempo={remaining:.6f}")
    return filters


def ffmpeg_text(kind: str) -> str:
    result = run(["ffmpeg", "-hide_banner", f"-{kind}"], check=True)
    return (result.stdout or "") + (result.stderr or "")


def has_filter(name: str) -> bool:
    return re.search(rf"\b{name}\b", ffmpeg_text("filters")) is not None


def has_encoder(name: str) -> bool:
    return re.search(rf"\b{name}\b", ffmpeg_text("encoders")) is not None


def has_nvidia_gpu() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    return run(["nvidia-smi"], check=False).returncode == 0


def select_video_encoder(args: argparse.Namespace) -> tuple[str, list[str]]:
    codec = args.codec
    if codec in {"auto", "nvenc"} and has_nvidia_gpu() and has_encoder("h264_nvenc"):
        return (
            "h264_nvenc",
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                args.nvenc_preset,
                "-tune",
                "hq",
                "-gpu",
                str(args.gpu_device),
                "-surfaces",
                "64",
                "-spatial_aq",
                "1",
                "-temporal_aq",
                "1",
                "-rc-lookahead",
                "16",
                "-rc",
                "vbr",
                "-cq",
                "18",
                "-b:v",
                "8M",
                "-maxrate",
                "14M",
                "-bufsize",
                "28M",
            ],
        )
    if codec == "nvenc":
        raise RuntimeError("NVENC was requested, but NVIDIA GPU encoding was not detected.")
    return (
        "libx264",
        [
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
        ],
    )


def relative_filter_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        value = resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        value = resolved.as_posix()
    value = value.replace(":", r"\:").replace("'", r"\'")
    return f"'{value}'"


def safe_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("_") or "song"


def hex_color(color: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*color)


def ffmpeg_hex(color: tuple[int, int, int]) -> str:
    return "0x{:02X}{:02X}{:02X}".format(*color)


def ass_color(color: tuple[int, int, int], alpha: int = 0) -> str:
    r, g, b = color
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def luminance(color: tuple[int, int, int]) -> float:
    r, g, b = [channel / 255 for channel in color]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def saturation(color: tuple[int, int, int]) -> float:
    r, g, b = [channel / 255 for channel in color]
    return colorsys.rgb_to_hsv(r, g, b)[1]


def blend(a: tuple[int, int, int], b: tuple[int, int, int], amount: float) -> tuple[int, int, int]:
    return tuple(round(x * (1 - amount) + y * amount) for x, y in zip(a, b))


def extract_palette(image_path: Path, count: int = 7) -> Palette:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        image.thumbnail((320, 320), Image.Resampling.LANCZOS)
        quantized = image.quantize(colors=count, method=Image.Quantize.MEDIANCUT)
        palette_data = quantized.getpalette() or []
        indexed_colors = quantized.getcolors(image.width * image.height) or []

    colors: list[tuple[int, int, int]] = []
    for _, index in sorted(indexed_colors, reverse=True):
        offset = index * 3
        color = tuple(palette_data[offset : offset + 3])
        if len(color) == 3 and color not in colors:
            colors.append(color)  # type: ignore[arg-type]

    if not colors:
        colors = [(32, 113, 169), (246, 191, 213), (8, 5, 26)]

    vivid = [c for c in colors if saturation(c) > 0.18 and 0.18 < luminance(c) < 0.92] or colors
    accent = max(vivid, key=lambda c: saturation(c) * 0.7 + luminance(c) * 0.3)
    secondary = max(colors, key=lambda c: abs(luminance(c) - 0.55) + saturation(c) * 0.2)
    darkest = min(colors, key=luminance)
    dark = blend((6, 4, 24), darkest, 0.55)
    return Palette(colors=colors, dark=dark, accent=accent, secondary=secondary)


def write_palette(path: Path, palette: Palette) -> None:
    data = {
        "colors": [hex_color(color) for color in palette.colors],
        "dark": hex_color(palette.dark),
        "accent": hex_color(palette.accent),
        "secondary": hex_color(palette.secondary),
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def process_audio(args: argparse.Namespace, output_dir: Path) -> Path:
    audio_path = Path(args.audio)
    out_path = output_dir / "nightcore_audio.m4a"

    cmd = ["ffmpeg", "-y", "-i", str(audio_path)]
    if args.preview_seconds:
        cmd += ["-t", str(args.preview_seconds)]

    if args.nightcore:
        filters: list[str]
        if args.nightcore_engine == "rubberband":
            filters = [
                f"rubberband=tempo={args.tempo}:pitch={args.pitch}:formant=shifted:pitchq=quality:transients=crisp",
                "aresample=44100:resampler=soxr:precision=28",
            ]
        else:
            sample_rate = ffprobe_sample_rate(audio_path)
            pitched_rate = max(8000, round(sample_rate * args.pitch))
            filters = [
                f"asetrate={pitched_rate}",
                "aresample=44100:resampler=soxr:precision=28",
                *atempo_filters(args.tempo / args.pitch),
            ]
        filters.extend(
            [
                "highpass=f=65",
                "lowpass=f=19000",
                "equalizer=f=3200:t=q:w=1.1:g=1.6",
                "highshelf=f=7600:g=2.0",
                "alimiter=limit=0.97",
            ]
        )
        audio_filter = ",".join(filters)
        cmd += ["-filter:a", audio_filter]

    cmd += ["-vn", "-ar", "44100", "-ac", "2", "-c:a", "aac", "-b:a", "192k", str(out_path)]
    run(cmd)
    return out_path


def parse_timestamp(value: str) -> float:
    value = value.strip().replace(",", ".")
    parts = value.split(":")
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    raise ValueError(f"Bad timestamp: {value}")


def parse_lrc(text: str, duration: float) -> list[LyricCue]:
    pending: list[tuple[float, str]] = []
    for line in text.splitlines():
        stamps = re.findall(r"\[(\d{1,2}:\d{2}(?:[.,]\d{1,3})?)\]", line)
        lyric = re.sub(r"\[[^\]]+\]", "", line).strip()
        if not lyric:
            continue
        for stamp in stamps:
            pending.append((parse_timestamp(stamp), lyric))

    pending.sort(key=lambda item: item[0])
    cues: list[LyricCue] = []
    for index, (start, lyric) in enumerate(pending):
        next_start = pending[index + 1][0] if index + 1 < len(pending) else min(duration, start + 4.2)
        cues.append(LyricCue(start, max(start + 0.5, next_start - 0.05), lyric))
    return cues


def parse_srt(text: str) -> list[LyricCue]:
    pattern = re.compile(
        r"(?:\d+\s*)?(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*"
        r"(\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})(.*?)(?=\n\s*\n|\Z)",
        re.S,
    )
    cues: list[LyricCue] = []
    for match in pattern.finditer(text):
        start = parse_timestamp(match.group(1))
        end = parse_timestamp(match.group(2))
        body = re.sub(r"<[^>]+>", "", match.group(3))
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        if lines:
            cues.append(LyricCue(start, end, " ".join(lines)))
    return cues


def parse_plain_lyrics(text: str, duration: float) -> list[LyricCue]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    slot = max(2.4, duration / len(lines))
    cues = []
    for index, line in enumerate(lines):
        start = min(duration, index * slot)
        end = min(duration, start + slot * 0.85)
        cues.append(LyricCue(start, end, line))
    return cues


def load_lyrics(path: Path, duration: float) -> list[LyricCue]:
    text = path.read_text(encoding="utf-8-sig")
    suffix = path.suffix.lower()
    if suffix == ".lrc":
        return parse_lrc(text, duration)
    if suffix in {".srt", ".vtt"}:
        return parse_srt(text)
    return parse_plain_lyrics(text, duration)


def ensure_whisper_model(path: Path) -> Path:
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".download")
    print(f"Downloading Whisper model to {path}...")
    with urllib.request.urlopen(DEFAULT_MODEL_URL) as response, temp_path.open("wb") as target:
        shutil.copyfileobj(response, target)
    temp_path.replace(path)
    return path


def auto_transcribe(audio_path: Path, args: argparse.Namespace, output_dir: Path) -> Path | None:
    if not has_filter("whisper"):
        print("FFmpeg whisper filter was not found; skipping automatic lyrics.")
        return None

    try:
        model_path = ensure_whisper_model(Path(args.whisper_model))
    except Exception as exc:
        print(f"Could not prepare Whisper model ({exc}); rendering without lyrics.")
        return None

    srt_path = output_dir / "auto_lyrics.srt"
    whisper_filter = (
        f"whisper=model={relative_filter_path(model_path)}:"
        f"language={args.language}:use_gpu=true:"
        f"destination={relative_filter_path(srt_path)}:format=srt:max_len=48"
    )
    result = run(
        ["ffmpeg", "-y", "-i", str(audio_path), "-vn", "-af", whisper_filter, "-f", "null", os.devnull],
        check=False,
    )
    if result.returncode != 0:
        print("Automatic lyric transcription failed; rendering without lyrics.")
        if result.stderr:
            print(result.stderr)
        return None
    return srt_path if srt_path.exists() else None


def ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    centiseconds = round(seconds * 100)
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centis = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def ass_escape(text: str) -> str:
    text = text.replace("\\", r"\\")
    text = text.replace("{", r"\{").replace("}", r"\}")
    return text.replace("\n", r"\N")


def lyric_text(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    if len(collapsed) <= 74:
        return collapsed
    return collapsed[:71].rstrip() + "..."


def write_ass(path: Path, cues: Iterable[LyricCue], duration: float, title: str, artist: str, palette: Palette) -> None:
    outline = blend(palette.dark, palette.accent, 0.2)
    shadow = palette.dark
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            "Style: Lyrics,Arial,58,"
            f"{ass_color((255, 255, 255))},{ass_color((255, 255, 255))},"
            f"{ass_color(outline, 40)},{ass_color(shadow, 70)},"
            "-1,0,0,0,100,100,0,0,1,3.5,4,8,60,60,9,1"
        ),
        (
            "Style: Artist,Bahnschrift,38,"
            f"{ass_color((255, 255, 255))},{ass_color((255, 255, 255))},"
            f"{ass_color(palette.dark, 10)},{ass_color((0, 0, 0), 80)},"
            "0,0,0,0,100,100,4,0,1,1.5,2,2,60,60,60,1"
        ),
        (
            "Style: Title,Bahnschrift,60,"
            f"{ass_color((255, 255, 255))},{ass_color((255, 255, 255))},"
            f"{ass_color(palette.dark, 0)},{ass_color((0, 0, 0), 70)},"
            "0,0,0,0,100,100,6,0,1,2,3,2,60,60,22,1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    end = ass_time(duration)
    if artist:
        lines.append(
            f"Dialogue: 0,{ass_time(0)},{end},Artist,,0,0,0,,"
            f"{{\\pos(960,952)\\fad(350,350)}}{ass_escape(artist.upper())}"
        )
    lines.append(
        f"Dialogue: 0,{ass_time(0)},{end},Title,,0,0,0,,"
        f"{{\\pos(960,1010)\\fad(350,350)}}{ass_escape(title.upper())}"
    )

    for cue in cues:
        if cue.end <= cue.start:
            continue
        text = ass_escape(lyric_text(cue.text))
        lines.append(
            f"Dialogue: 1,{ass_time(cue.start)},{ass_time(min(cue.end, duration))},Lyrics,,0,0,0,,"
            f"{{\\blur0.6\\fad(110,130)}}{text}"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_filter_complex(args: argparse.Namespace, ass_path: Path, palette: Palette) -> str:
    width = args.width
    height = args.height
    fps = args.fps
    bar_h = round(height * 0.089)
    blur_radius = min(14, max(6, round(bar_h * 0.18)))
    viz_h = round(height * args.visualizer_height)
    half_width = width // 2
    half_bins = max(96, half_width // args.bar_chunk)
    edge_blur = min(3, max(1, round(height * 0.002)))
    viz_blur = min(8, max(3, round(viz_h * 0.035)))
    dark = palette.dark
    red = (255, 28, 96)
    green = (70, 255, 135)
    cyan = blend((0, 230, 255), palette.accent, 0.12)
    blue = blend((0, 120, 255), palette.accent, 0.15)
    arc_power = 1.85
    arc_lift = args.arc_side_height - args.arc_center_height
    arc_expr = f"H-(H*{args.arc_center_height:.4f}+H*{arc_lift:.4f}*pow(abs(2*X/W-1),{arc_power}))"

    return ";".join(
        [
            "[1:a]asplit=2[aud][avis]",
            (
                f"[0:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},setsar=1,"
                f"zoompan=z='1.060+0.004*sin(on/720)':"
                f"x='iw/2-(iw/zoom/2)+{args.pan_pixels}*sin(on/520)':"
                f"y='ih/2-(ih/zoom/2)+{max(1.0, args.pan_pixels * 0.7):.2f}*cos(on/640)':"
                f"d=1:s={width}x{height}:fps={fps},"
                "format=rgb24,eq=saturation=1.12:contrast=1.03:brightness=0.015,format=rgba[bg0]"
            ),
            "[bg0]split=3[clean][redsrc][greensrc]",
            (
                f"[redsrc]edgedetect=low=0.045:high=0.145:mode=wires,format=rgba,"
                f"colorkey=0x000000:0.18:0.06,boxblur={edge_blur}:1,"
                f"lutrgb=r={red[0]}:g={red[1]}:b={red[2]},colorchannelmixer=aa=0.34[rededge]"
            ),
            (
                f"[greensrc]edgedetect=low=0.045:high=0.145:mode=wires,format=rgba,"
                f"colorkey=0x000000:0.18:0.06,boxblur={edge_blur}:1,"
                f"lutrgb=r={green[0]}:g={green[1]}:b={green[2]},colorchannelmixer=aa=0.30[greenedge]"
            ),
            "[clean][rededge]overlay=x=-3:y=0[edgea]",
            "[edgea][greenedge]overlay=x=3:y=0[bgshift]",
            "[bgshift]split=2[stagebase][barsrc]",
            (
                f"[barsrc]crop={width}:{bar_h}:0:0,boxblur={blur_radius}:1,format=rgba,"
                "colorchannelmixer=aa=0.78[barblur]"
            ),
            "[stagebase][barblur]overlay=0:0[barred0]",
            (
                f"[barred0]drawbox=x=0:y=0:w=iw:h={bar_h}:color=white@0.12:t=fill,"
                f"drawbox=x=0:y={bar_h - 2}:w=iw:h=2:color=white@0.58:t=fill[stage0]"
            ),
            (
                f"color=c=black@0.0:s={width}x{height}:r={fps},format=rgba,"
                f"geq=r={dark[0]}:g={dark[1]}:b={dark[2]}:"
                f"a='if(gte(Y,{arc_expr}),255,0)'[arcfill]"
            ),
            (
                f"color=c=black@0.0:s={width}x{height}:r={fps},format=rgba,"
                f"geq=r={blue[0]}:g={blue[1]}:b={blue[2]}:"
                f"a='if(lte(abs(Y-({arc_expr})),3),255,0)',"
                f"boxblur={max(3, edge_blur * 3)}:1,colorchannelmixer=aa=0.82[arcglow]"
            ),
            (
                f"[avis]volume={args.visual_gain},"
                f"showfreqs=s={half_bins}x{viz_h}:rate={fps}:mode=bar:ascale=sqrt:"
                "fscale=log:win_size=4096:averaging=5:colors=white|white,"
                "tmix=frames=3:weights='1 2 1',"
                f"scale={half_width}:{viz_h}:flags=neighbor,"
                "format=rgba,colorkey=0x000000:0.035:0.05[vizhalf]"
            ),
            "[vizhalf]split=2[vizleftmask][vizrighttmp]",
            "[vizrighttmp]hflip[vizrightmask]",
            "[vizleftmask][vizrightmask]hstack=inputs=2[vizmask0]",
            "[vizmask0]split=4[vizmainmask][vizredmask][vizgreenmask][vizglowmask]",
            (
                f"[vizglowmask]boxblur={viz_blur}:1,lutrgb=r={blue[0]}:g={blue[1]}:b={blue[2]},"
                "colorchannelmixer=aa=0.42[vizglow]"
            ),
            (
                f"[vizredmask]lutrgb=r={red[0]}:g={red[1]}:b={red[2]},"
                "colorchannelmixer=aa=0.48[vizred]"
            ),
            (
                f"[vizgreenmask]lutrgb=r={cyan[0]}:g={cyan[1]}:b={cyan[2]},"
                "colorchannelmixer=aa=0.46[vizgreen]"
            ),
            (
                f"[vizmainmask]lutrgb=r={dark[0]}:g={dark[1]}:b={dark[2]},"
                "colorchannelmixer=aa=0.99[vizmain]"
            ),
            "[stage0][vizglow]overlay=x=0:y=main_h-overlay_h[vglow]",
            "[vglow][vizred]overlay=x=-4:y=main_h-overlay_h[v1]",
            "[v1][vizgreen]overlay=x=4:y=main_h-overlay_h[v2]",
            "[v2][vizmain]overlay=x=0:y=main_h-overlay_h[vbars]",
            "[vbars][arcfill]overlay=0:0[vfill]",
            "[vfill][arcglow]overlay=0:0[v3]",
            f"[v3]ass=filename={relative_filter_path(ass_path)},format=yuv420p[vout]",
        ]
    )


def build_custom_filter_complex(args: argparse.Namespace, ass_path: Path, palette: Palette) -> str:
    width = args.width
    height = args.height
    fps = args.fps
    bar_h = round(height * 0.089)
    blur_radius = min(14, max(6, round(bar_h * 0.18)))
    edge_blur = min(3, max(1, round(height * 0.002)))
    red = (255, 28, 96)
    green = (70, 255, 135)

    return ";".join(
        [
            "[1:a]anull[aud]",
            (
                f"[0:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
                f"crop={width}:{height},setsar=1,"
                f"zoompan=z='1.060+0.004*sin(on/720)':"
                f"x='iw/2-(iw/zoom/2)+{args.pan_pixels}*sin(on/520)':"
                f"y='ih/2-(ih/zoom/2)+{max(1.0, args.pan_pixels * 0.7):.2f}*cos(on/640)':"
                f"d=1:s={width}x{height}:fps={fps},"
                "format=rgb24,eq=saturation=1.12:contrast=1.03:brightness=0.015,format=rgba[bg0]"
            ),
            "[bg0]split=3[clean][redsrc][greensrc]",
            (
                f"[redsrc]edgedetect=low=0.045:high=0.145:mode=wires,format=rgba,"
                f"colorkey=0x000000:0.18:0.06,boxblur={edge_blur}:1,"
                f"lutrgb=r={red[0]}:g={red[1]}:b={red[2]},colorchannelmixer=aa=0.34[rededge]"
            ),
            (
                f"[greensrc]edgedetect=low=0.045:high=0.145:mode=wires,format=rgba,"
                f"colorkey=0x000000:0.18:0.06,boxblur={edge_blur}:1,"
                f"lutrgb=r={green[0]}:g={green[1]}:b={green[2]},colorchannelmixer=aa=0.30[greenedge]"
            ),
            "[clean][rededge]overlay=x=-3:y=0[edgea]",
            "[edgea][greenedge]overlay=x=3:y=0[bgshift]",
            "[bgshift]split=2[stagebase][barsrc]",
            (
                f"[barsrc]crop={width}:{bar_h}:0:0,boxblur={blur_radius}:1,format=rgba,"
                "colorchannelmixer=aa=0.78[barblur]"
            ),
            "[stagebase][barblur]overlay=0:0[barred0]",
            (
                f"[barred0]drawbox=x=0:y=0:w=iw:h={bar_h}:color=white@0.12:t=fill,"
                f"drawbox=x=0:y={bar_h - 2}:w=iw:h=2:color=white@0.58:t=fill[stage0]"
            ),
            "[stage0][2:v]overlay=0:0:format=auto:shortest=1[v3]",
            f"[v3]ass=filename={relative_filter_path(ass_path)},format=yuv420p[vout]",
        ]
    )


def read_audio_mono(audio_path: Path, sample_rate: int) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-",
    ]
    print("$ " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Could not decode audio for visualizer.\n{stderr}")
    samples = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        return np.zeros(sample_rate, dtype=np.float32)
    return np.nan_to_num(samples, copy=False)


def spectrum_levels(samples: np.ndarray, duration: float, fps: int, bars: int, sample_rate: int) -> np.ndarray:
    frame_count = max(1, math.ceil(duration * fps))
    half_bars = bars // 2
    window_size = 4096
    hop = sample_rate / fps
    window = np.hanning(window_size).astype(np.float32)
    freqs = np.fft.rfftfreq(window_size, 1 / sample_rate)
    edges = np.geomspace(45, 1450, half_bars + 1)
    edge_indices = np.searchsorted(freqs, edges)
    edge_indices = np.clip(edge_indices, 1, len(freqs) - 1)

    raw = np.zeros((frame_count, half_bars), dtype=np.float32)
    padded = np.pad(samples, (window_size, window_size), mode="constant")

    for frame_index in range(frame_count):
        center = int(frame_index * hop) + window_size
        start = center - window_size // 2
        segment = padded[start : start + window_size]
        if segment.size < window_size:
            segment = np.pad(segment, (0, window_size - segment.size), mode="constant")
        magnitudes = np.abs(np.fft.rfft(segment * window))
        for bar_index in range(half_bars):
            lo = edge_indices[bar_index]
            hi = max(lo + 1, edge_indices[bar_index + 1])
            raw[frame_index, bar_index] = float(np.mean(magnitudes[lo:hi]))

    raw = np.log1p(raw * 18.0)
    per_band = np.percentile(raw, 92, axis=0)
    norm = raw / np.maximum(per_band, 1e-4)
    bass_to_mid_weight = np.linspace(1.28, 0.68, half_bars, dtype=np.float32)
    norm *= bass_to_mid_weight
    norm = np.clip(norm, 0.0, 1.35) / 1.35
    norm = np.clip((norm - 0.26) / 0.74, 0.0, 1.0)
    norm = np.power(norm, 1.15)

    smoothed = np.zeros_like(norm)
    previous = np.zeros(half_bars, dtype=np.float32)
    for frame_index, current in enumerate(norm):
        attack = np.where(current > previous, 0.68, 0.15).astype(np.float32)
        previous = previous * (1.0 - attack) + current * attack
        smoothed[frame_index] = previous

    return np.concatenate([smoothed, smoothed[:, ::-1]], axis=1)


def smooth_rows(values: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return values.copy()
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * np.square(offsets / max(1.0, radius * 0.55)))
    kernel /= kernel.sum()
    padded = np.pad(values, ((0, 0), (radius, radius)), mode="edge")
    smoothed = np.zeros_like(values)
    for index, weight in enumerate(kernel):
        smoothed += padded[:, index : index + values.shape[1]] * weight
    return smoothed


def sparse_peak_rows(values: np.ndarray, minimum_gate: float = 0.36, percentile: float = 78.0) -> np.ndarray:
    frame_gate = np.percentile(values, percentile, axis=1, keepdims=True)
    local_gate = smooth_rows(values, radius=5) * 0.98
    gate = np.maximum(minimum_gate, np.minimum(frame_gate * 0.92, local_gate))
    peaks = np.clip((values - gate) / np.maximum(1.0 - gate, 1e-3), 0.0, 1.0)
    peaks = smooth_rows(peaks, radius=1)
    return np.power(np.clip(peaks * 1.25, 0.0, 1.0), 0.88)


def fill_rgba_rect(frame: np.ndarray, x0: int, x1: int, y0: int, y1: int, color: tuple[int, int, int, int]) -> None:
    height, width, _ = frame.shape
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    if x1 <= x0 or y1 <= y0:
        return
    frame[y0:y1, x0:x1] = color


def write_visualizer_frame(
    frame: np.ndarray,
    tops: np.ndarray,
    bar_edges: list[tuple[int, int]],
    colors: dict[str, tuple[int, int, int, int]],
) -> None:
    height = frame.shape[0]
    frame.fill(0)

    for top, (x0, x1) in zip(tops, bar_edges):
        top_i = int(top)
        fill_rgba_rect(frame, x0 - 4, x1 - 1, top_i - 1, height, colors["red"])
        fill_rgba_rect(frame, x0 + 1, x1 + 4, top_i - 1, height, colors["green"])
        fill_rgba_rect(frame, x0 - 2, x1 + 2, top_i - 4, min(height, top_i + 6), colors["glow"])

    for top, (x0, x1) in zip(tops, bar_edges):
        top_i = int(top)
        fill_rgba_rect(frame, x0, x1, top_i, height, colors["dark"])
        fill_rgba_rect(frame, x0, x1, top_i - 2, min(height, top_i + 2), colors["edge"])


def generate_visualizer_overlay(args: argparse.Namespace, audio_path: Path, palette: Palette, duration: float, output_dir: Path) -> Path:
    width = args.width
    height = args.height
    fps = args.fps
    bars = max(48, args.visualizer_bars)
    if bars % 2:
        bars += 1

    overlay_path = output_dir / "_syrex_visualizer_overlay.mov"
    sample_rate = 44100
    samples = read_audio_mono(audio_path, sample_rate)
    levels = spectrum_levels(samples, duration, fps, bars, sample_rate)
    frame_count = levels.shape[0]

    x_positions = (np.arange(bars, dtype=np.float32) + 0.5) / bars
    edge_distance = np.minimum(x_positions, 1.0 - x_positions)
    fade_t = np.clip((edge_distance - 0.018) / 0.078, 0.0, 1.0)
    edge_fade = 0.28 + 0.72 * (fade_t * fade_t * (3.0 - 2.0 * fade_t))
    frequency_weight = np.full(bars, 0.58, dtype=np.float32)
    for center, width_boost, radius in (
        (0.11, 0.72, 0.045),
        (0.27, 0.44, 0.055),
        (0.42, 0.34, 0.050),
        (0.58, 0.34, 0.050),
        (0.73, 0.44, 0.055),
        (0.89, 0.72, 0.045),
    ):
        frequency_weight += width_boost * np.exp(-np.square((x_positions - center) / radius)).astype(np.float32)
    center_dip = 1.0 - 0.10 * np.exp(-np.square((x_positions - 0.5) / 0.10)).astype(np.float32)
    frequency_weight *= edge_fade.astype(np.float32) * center_dip
    levels = np.clip(levels * frequency_weight[None, :], 0.0, 1.0)

    quiet_body = np.clip((levels - 0.20) / 0.80, 0.0, 1.0)
    broad_body = smooth_rows(quiet_body, radius=7)
    local_body = smooth_rows(quiet_body, radius=3)
    terrain_levels = np.power(np.clip(broad_body * 0.68 + local_body * 0.22, 0.0, 1.0), 1.35)
    motion_template = np.zeros(bars, dtype=np.float32)
    for center, amount, radius in (
        (0.11, 0.55, 0.036),
        (0.27, 0.42, 0.046),
        (0.42, 0.35, 0.042),
        (0.58, 0.35, 0.042),
        (0.73, 0.42, 0.046),
        (0.89, 0.55, 0.036),
    ):
        motion_template += amount * np.exp(-np.square((x_positions - center) / radius)).astype(np.float32)
    motion_pulse = np.percentile(levels, 88, axis=1, keepdims=True)
    peak_source = np.maximum(levels, motion_pulse * motion_template[None, :])
    peak_levels = sparse_peak_rows(np.clip(peak_source, 0.0, 1.0))
    distance = np.abs(2.0 * x_positions - 1.0)
    arc_power = 1.85
    minimum_round_height = height * (
        args.arc_side_height + (args.arc_center_height - args.arc_side_height) * (1.0 - np.power(distance, arc_power))
    )
    max_height = np.maximum(height * args.visualizer_height, minimum_round_height + 1)
    peak_height = height * args.visualizer_peak_height
    bar_edges = [(math.floor(i * width / bars), math.ceil((i + 1) * width / bars)) for i in range(bars)]

    dark = blend((3, 4, 18), palette.dark, 0.68)
    edge = blend((0, 132, 255), palette.accent, 0.18)
    green = blend((0, 238, 255), palette.accent, 0.10)
    colors = {
        "red": (255, 22, 92, 120),
        "green": (*green, 130),
        "glow": (*edge, 120),
        "dark": (*dark, 255),
        "edge": (*edge, 235),
    }

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "qtrle",
        "-pix_fmt",
        "argb",
        str(overlay_path),
    ]
    print("$ " + " ".join(cmd))
    process = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None

    frame = np.zeros((height, width, 4), dtype=np.uint8)
    try:
        for frame_index in range(frame_count):
            total_height = (
                minimum_round_height
                + terrain_levels[frame_index] * height * args.visualizer_terrain_height
                + peak_levels[frame_index] * peak_height
            )
            total_height = np.minimum(total_height, max_height)
            step = max(4, round(height * 0.011))
            total_height = np.ceil(total_height / step) * step
            total_height = np.maximum(total_height, minimum_round_height)
            tops = np.rint(height - total_height).astype(np.int32)
            write_visualizer_frame(frame, tops, bar_edges, colors)
            process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()

    stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"Could not render custom visualizer overlay.\n{stderr}")
    return overlay_path


def render_video(
    args: argparse.Namespace,
    audio_path: Path,
    ass_path: Path,
    palette: Palette,
    duration: float,
    overlay_path: Path | None = None,
) -> None:
    output = Path(args.output)
    filter_complex = (
        build_custom_filter_complex(args, ass_path, palette)
        if overlay_path is not None
        else build_filter_complex(args, ass_path, palette)
    )
    encoder_name, encoder_args = select_video_encoder(args)
    print(f"Video encoder: {encoder_name}")

    gpu_init_args: list[str] = []
    if encoder_name == "h264_nvenc" and args.gpu_max:
        gpu_init_args = [
            "-init_hw_device",
            f"cuda=syrex_gpu:{args.gpu_device}",
            "-filter_hw_device",
            "syrex_gpu",
        ]

    cmd = [
        "ffmpeg",
        "-y",
        *gpu_init_args,
        "-loop",
        "1",
        "-framerate",
        str(args.fps),
        "-t",
        f"{duration:.3f}",
        "-i",
        str(Path(args.image)),
        "-i",
        str(audio_path),
    ]

    if overlay_path is not None:
        cmd += ["-i", str(overlay_path)]

    cmd += [
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "[aud]",
        *encoder_args,
        "-r",
        str(args.fps),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output),
    ]

    result = run(cmd, check=False)
    if result.returncode == 0:
        return

    if args.codec == "auto" and encoder_name == "h264_nvenc":
        print("NVENC render failed; retrying with libx264.")
        args.codec = "x264"
        render_video(args, audio_path, ass_path, palette, duration)
        return

    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    raise RuntimeError("Video render failed.")


def cover_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.fit(image.convert("RGB"), size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / path,
        Path("C:/Windows/Fonts") / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default(size=size)


def wrap_title(title: str) -> list[str]:
    words = title.upper().split()
    if len(words) <= 2:
        return [" ".join(words)]
    if len(words) == 3:
        return [" ".join(words[:2]), words[2]]

    best: tuple[int, list[str]] | None = None
    for split in range(1, len(words)):
        lines = [" ".join(words[:split]), " ".join(words[split:])]
        score = abs(len(lines[0]) - len(lines[1]))
        if best is None or score < best[0]:
            best = (score, lines)
    return best[1] if best else [" ".join(words)]


def fit_font(lines: list[str], font_name: str, max_width: int, start_size: int) -> ImageFont.FreeTypeFont:
    size = start_size
    probe = Image.new("RGB", (10, 10))
    draw = ImageDraw.Draw(probe)
    while size > 34:
        candidate = font(font_name, size)
        widest = max(draw.textbbox((0, 0), line, font=candidate, stroke_width=10)[2] for line in lines)
        if widest <= max_width:
            return candidate
        size -= 2
    return font(font_name, size)


def make_thumbnail(args: argparse.Namespace, palette: Palette) -> None:
    output = Path(args.thumbnail)
    size = (1280, 720)
    with Image.open(args.image) as source:
        base = cover_image(source, size)

    base = ImageEnhance.Color(base).enhance(1.12)
    base = ImageEnhance.Contrast(base).enhance(1.04)
    base = ImageEnhance.Brightness(base).enhance(1.03)

    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    accent = blend((18, 86, 150), palette.accent, 0.35)
    dark = blend((7, 25, 67), palette.dark, 0.35)
    draw.polygon([(0, 720), (0, 578), (238, 720)], fill=(*accent, 226))
    draw.polygon([(0, 720), (0, 644), (118, 720)], fill=(*dark, 230))

    for y in range(430, 720):
        alpha = int((y - 430) / 290 * 120)
        draw.line([(0, y), (1280, y)], fill=(0, 0, 0, alpha))

    base = Image.alpha_composite(base.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(base)

    logo_center = (80, 646)
    logo_radius = 62
    draw.ellipse(
        [
            logo_center[0] - logo_radius,
            logo_center[1] - logo_radius,
            logo_center[0] + logo_radius,
            logo_center[1] + logo_radius,
        ],
        fill=(255, 255, 255, 245),
        outline=(*dark, 255),
        width=4,
    )
    logo_font = font("arialbd.ttf", 66)
    initial = (args.artist or args.title or "S").strip()[:1].upper()
    bbox = draw.textbbox((0, 0), initial, font=logo_font)
    draw.text(
        (logo_center[0] - (bbox[2] - bbox[0]) / 2, logo_center[1] - (bbox[3] - bbox[1]) / 2 - 7),
        initial,
        font=logo_font,
        fill=(*accent, 255),
        stroke_width=2,
        stroke_fill=(255, 255, 255, 255),
    )

    lines = wrap_title(args.title)
    title_font = fit_font(lines, "ariblk.ttf", 1030, 84)
    line_boxes = [draw.textbbox((0, 0), line, font=title_font, stroke_width=10) for line in lines]
    line_heights = [box[3] - box[1] for box in line_boxes]
    total_height = sum(line_heights) + (len(lines) - 1) * 2
    y = 528 - total_height / 2
    fill = blend((12, 67, 122), palette.accent, 0.24)
    for line, height in zip(lines, line_heights):
        bbox = draw.textbbox((0, 0), line, font=title_font, stroke_width=10)
        x = (1280 - (bbox[2] - bbox[0])) / 2
        draw.text((x + 5, y + 6), line, font=title_font, fill=(0, 0, 0, 120), stroke_width=12, stroke_fill=(0, 0, 0, 80))
        draw.text((x, y), line, font=title_font, fill=(*fill, 255), stroke_width=10, stroke_fill=(255, 255, 255, 255))
        draw.text((x, y), line, font=title_font, fill=(*fill, 255), stroke_width=2, stroke_fill=(*dark, 255))
        y += height + 2

    output.parent.mkdir(parents=True, exist_ok=True)
    base.convert("RGB").save(output, quality=94, subsampling=1)


def collect_lyrics(args: argparse.Namespace, audio_path: Path, duration: float, output_dir: Path) -> list[LyricCue]:
    if args.lyrics.lower() == "none":
        return []

    if args.lyrics.lower() == "auto":
        srt_path = auto_transcribe(audio_path, args, output_dir)
        return load_lyrics(srt_path, duration) if srt_path else []

    lyric_path = Path(args.lyrics)
    if not lyric_path.exists():
        print(f"Lyrics file not found: {lyric_path}. Rendering without lyrics.")
        return []
    return load_lyrics(lyric_path, duration)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a Syrex-style nightcore music visualizer.")
    parser.add_argument("--image", default="anime_girl.png", help="Background image.")
    parser.add_argument("--audio", default="FallenKingdom.wav", help="Song/audio file.")
    parser.add_argument("--title", default=None, help="Song title shown in the video and thumbnail.")
    parser.add_argument("--artist", default="SYREX", help="Artist/channel label above the song title.")
    parser.add_argument("--lyrics", default="auto", help="Lyrics source: auto, none, .lrc, .srt, or plain text.")
    parser.add_argument("--language", default="auto", help="Whisper language code for --lyrics auto.")
    parser.add_argument("--whisper-model", default="models/ggml-base.en.bin", help="Local whisper.cpp ggml model path.")
    parser.add_argument("--output", default="output/syrex_visualizer.mp4", help="Rendered video path.")
    parser.add_argument("--thumbnail", default="output/syrex_thumbnail.jpg", help="Rendered thumbnail path.")
    parser.add_argument("--width", type=int, default=1920, help="Video width.")
    parser.add_argument("--height", type=int, default=1080, help="Video height.")
    parser.add_argument("--fps", type=int, default=60, help="Video frame rate.")
    parser.add_argument("--codec", choices=["auto", "nvenc", "x264"], default="nvenc", help="Video encoder.")
    parser.add_argument("--gpu-device", type=int, default=0, help="NVIDIA GPU index for NVENC/CUDA.")
    parser.add_argument("--nvenc-preset", default="p1", help="NVENC preset, p1 is fastest and keeps work on GPU encode.")
    parser.add_argument("--gpu-max", action=argparse.BooleanOptionalAction, default=True, help="Create a CUDA device context for the render.")
    parser.add_argument("--preview-seconds", type=float, default=None, help="Render only the first N seconds.")
    parser.add_argument("--tempo", type=float, default=1.12, help="Nightcore tempo multiplier.")
    parser.add_argument("--pitch", type=float, default=1.12, help="Nightcore pitch multiplier.")
    parser.add_argument(
        "--nightcore-engine",
        choices=["classic", "rubberband"],
        default="classic",
        help="Classic resampling is cleaner; rubberband allows independent pitch/tempo but can artifact.",
    )
    parser.add_argument(
        "--visualizer-engine",
        choices=["custom", "ffmpeg"],
        default="custom",
        help="Custom draws the Syrex curved block silhouette; ffmpeg uses showfreqs fallback.",
    )
    parser.add_argument("--visual-gain", type=float, default=18.0, help="Boost only the fallback FFmpeg visualizer reaction.")
    parser.add_argument("--visualizer-height", type=float, default=0.30, help="Maximum bottom visualizer height as a frame fraction.")
    parser.add_argument("--visualizer-terrain-height", type=float, default=0.028, help="Smooth back-bars terrain height as a frame fraction.")
    parser.add_argument("--visualizer-peak-height", type=float, default=0.160, help="Sharp front-bars peak height as a frame fraction.")
    parser.add_argument("--visualizer-bars", type=int, default=96, help="Custom visualizer block count across the full width.")
    parser.add_argument("--arc-center-height", type=float, default=0.118, help="Curved visualizer baseline height at center as a frame fraction.")
    parser.add_argument("--arc-side-height", type=float, default=0.035, help="Curved visualizer baseline height at left/right sides as a frame fraction.")
    parser.add_argument("--bar-chunk", type=int, default=12, help="Fallback FFmpeg engine bar chunk size.")
    parser.add_argument("--pan-pixels", type=float, default=6.0, help="Slow background pan distance in pixels.")
    parser.add_argument("--keep-temp", action="store_true", help="Keep generated intermediate visualizer overlay files.")
    parser.set_defaults(nightcore=True)
    parser.add_argument("--nightcore", dest="nightcore", action="store_true", help="Enable nightcore audio processing.")
    parser.add_argument("--no-nightcore", dest="nightcore", action="store_false", help="Disable nightcore audio processing.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_tool("ffmpeg")
    require_tool("ffprobe")

    args.image = str(Path(args.image))
    args.audio = str(Path(args.audio))
    if args.title is None:
        args.title = safe_stem(Path(args.audio)).replace("_", " ").upper()

    output_dir = Path(args.output).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    palette = extract_palette(Path(args.image))
    write_palette(output_dir / "palette.json", palette)
    print("Palette:", ", ".join(hex_color(color) for color in palette.colors))

    audio_path = process_audio(args, output_dir)
    duration = ffprobe_duration(audio_path)
    cues = collect_lyrics(args, audio_path, duration, output_dir)
    print(f"Lyrics cues: {len(cues)}")

    ass_path = output_dir / "render.ass"
    write_ass(ass_path, cues, duration, args.title, args.artist, palette)

    overlay_path: Path | None = None
    if args.visualizer_engine == "custom":
        overlay_path = generate_visualizer_overlay(args, audio_path, palette, duration, output_dir)

    try:
        render_video(args, audio_path, ass_path, palette, duration, overlay_path)
    finally:
        if overlay_path is not None and overlay_path.exists() and not args.keep_temp:
            overlay_path.unlink()
    make_thumbnail(args, palette)

    print(f"Video: {Path(args.output).resolve()}")
    print(f"Thumbnail: {Path(args.thumbnail).resolve()}")
    print(f"Nightcore audio: {audio_path.resolve()}")
    print(f"Palette: {(output_dir / 'palette.json').resolve()}")


if __name__ == "__main__":
    main()
