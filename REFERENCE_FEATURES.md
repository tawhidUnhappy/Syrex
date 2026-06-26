# SyrexExample Visual Checklist

Measured from `SyrexExample.mp4` frames at 5, 15, 30, 45, 60, 90, and 120 seconds.

## Video

- 1920x1080, 60 fps, 16:9.
- Anime image fills the whole frame with no side borders.
- Background movement is slow and smooth, not tied to audio.
- Subtle RGB/chromatic edge separation appears on image outlines.

## Top Lyrics

- A blurred translucent strip covers the top ~8.7% of the frame.
- The strip has a thin white divider line at the bottom.
- Lyrics are centered in the strip, white, bold, rounded, with blue/purple outline and soft shadow.
- Lyrics can sit slightly above center in the strip; no large lyric card.

## Bottom Visualizer

- The bottom shape is one object: the half-circle and the bars are the same filled audio-reactive silhouette.
- The silhouette is mirrored left/right around the center.
- Most frames keep the filled body low:
  - median height ~9-11% of frame.
  - common body height ~8-14% of frame.
  - occasional towers reach ~20-27% of frame.
- The curved baseline is shallow:
  - edges sit very low, around 3-5% of frame height.
  - center sits around 11-13% of frame height.
- The curved baseline is a hard minimum floor:
  - middle columns cannot drop below the round body height, even when audio is quiet.
  - side columns can sit much lower because the round floor tapers down near the edges.
- Bars are thick block steps, not thin comb lines.
- Bars are sparse: only stronger frequency groups rise into towers; quiet bands stay near the curved body.
- Large tower clusters often appear near both outer sides and at mirrored mid-band positions.
- The top edge has a bright cyan/blue glow.
- Red/magenta and cyan/green offset outlines appear slightly left/right of the dark body.
- The filled body is very dark navy/near-black with little transparency.

## Song Text

- Artist label is small, thin, uppercase, centered on the dark bottom silhouette.
- Title is below the artist, larger uppercase, centered.
- Text sits inside/on top of the visualizer body, not above it.
- Title/artist do not move with the bars.

## Build Targets

- Prefer a custom audio-analyzed visualizer over FFmpeg `showfreqs`.
- Use a mirrored spectrum.
- Make the visualizer sparse by thresholding weak bands.
- Draw the curved body as the base of the same block silhouette.
- Use fewer, wider bins and quantized vertical steps.
- Use two conceptual bar layers like the Avee template: a low smoothed back terrain and sharper front peak clusters.
- Keep GPU/NVENC for final encoding; audio analysis and overlay generation are CPU/NumPy.
