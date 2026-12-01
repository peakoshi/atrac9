# Changelog

## Unreleased

- Reject undersized band-extension declarations before reading their fields.
- Apply the IMDCT window directly from the transform workspace, saving 2 KiB of scratch per decoder.
- Skip precision-mask calculation in gradient mode zero.
- Report partial final superframes in the complete-stream usage example.

## 0.1.0

First release.

- Frame and superframe decoding to interleaved `i16` or `f32` PCM.
- Every sample rate, channel layout (mono to 7.1) and superframe size.
- Gapless trimming of encoder delay and stream length.
- `Decoder::new_max` and `reconfigure` reuse one decoder across streams without allocating.
