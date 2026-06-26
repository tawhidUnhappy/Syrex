# Syrex Visualizer

Generate a Syrex-style nightcore visualizer from an image and a song.

## Quick Start

```powershell
uv run python main.py --image anime_girl.png --audio FallenKingdom.wav --title "Fallen Kingdom" --artist "Syrex"
```

Outputs are written to `output/`:

- `syrex_visualizer.mp4`
- `syrex_thumbnail.jpg`
- `nightcore_audio.m4a`
- `palette.json`

## Lyrics

By default `--lyrics auto` uses FFmpeg's Whisper filter and downloads a local whisper.cpp model to `models/` if needed. For exact timing, pass your own lyrics:

```powershell
uv run python main.py --image anime_girl.png --audio song.mp3 --lyrics lyrics.lrc --title "Song Name"
```

Use `--lyrics none` to skip lyrics.

## Faster Preview

```powershell
uv run python main.py --preview-seconds 12 --lyrics none --fps 30 --width 1280 --height 720
```

The default `custom` visualizer draws the half-circle and the bars as one audio-reactive block shape.
It uses a low smooth terrain layer, sparse front peaks, and pulse-driven cluster positions similar to the Avee/Syrex layout.
Raise `--visualizer-peak-height` if the blocks should jump higher, or lower it for a calmer look.
Use `--pan-pixels 3` for an even slower background drift.
Use `--arc-center-height` and `--arc-side-height` to tune the hard minimum curved floor of the visualizer.
Use `--visualizer-bars 80` for chunkier blocks or `--visualizer-bars 128` for thinner blocks.

```powershell
uv run python main.py --visualizer-engine custom --arc-center-height 0.118 --arc-side-height 0.035 --visualizer-height 0.30 --visualizer-terrain-height 0.028 --visualizer-peak-height 0.16 --visualizer-bars 96
```

See `REFERENCE_FEATURES.md` for the measured checklist from `SyrexExample.mp4`.

The default nightcore engine uses clean sample-rate resampling to avoid pitch-shifter glitches:

```powershell
uv run python main.py --tempo 1.12 --pitch 1.12
```

Use `--nightcore-engine rubberband` only when you need separate pitch and tempo control.

The script defaults to NVIDIA NVENC on GPU 0. Use `--codec auto` only if you want x264 fallback.
