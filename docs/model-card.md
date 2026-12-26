---
license: mit
tags:
  - audio
  - audio-generation
  - drums
  - flow-matching
  - diffusion-transformer
  - webgpu
---

# kicks: latent drum models for the browser

Three small diffusion transformers that make a kick, a snare or a hi-hat from
five sliders, and the decoder they share. The files are in the format of the
[WebGPU demo](https://klaibercore.github.io/portfolio/projects/kicks/#neural).
The code, the training and the full record are in
[klaibercore/kicks](https://github.com/klaibercore/kicks).

**Nobody has judged these sounds in a blind listening test.** Every number below
is a measurement.

## What is in here

| File | Contents | Weights | Size |
|---|---|---|---|
| `kick.bin`, `snare.bin`, `hihat.bin` | one transformer each: 12 layers, width 384, 128 frames of 72 numbers | 33.3 million each | 37 MB each |
| `decoder.bin` | frames to 65,536 samples at 44.1 kHz, mono | 54.2 million | 54 MB |
| `manifest.json` | shape, type, place and checksum of every tensor, slider names, guidance | | |

Weights are stored with 8 bits and one scale per output. Biases, scales and the
small layers that read the sliders are 32-bit floats. `scripts/export_web.py` in
the repository writes these files from the PyTorch checkpoints and documents the
layout.

## How it works

A frozen encoder, the one of [DAC](https://github.com/descriptinc/descript-audio-codec),
turned each training hit into 128 frames of 72 numbers. A transformer learned by
flow matching to write such frames from noise. Ten Heun steps with guidance 1.5
make one hit, and a decoder tuned on drums turns the frames into sound. Sliders
enter as their place in the training sounds, so 0.5 is always the median.

## Measurements

64 slider settings per drum, taken from hits that no model trained on or was
selected with.

| | Likeness, original weights | Likeness, these files | Real unseen hits | Sliders followed, original | Sliders followed, these files |
|---|---|---|---|---|---|
| Kick | 98.2 | 98.2 | 95.9 | 0.87 | 0.87 |
| Snare | 97.6 | 97.4 | 97.6 | 0.92 | 0.92 |
| Hi-hat | 96.0 | 96.0 | 96.3 | 0.91 | 0.91 |

- **Likeness** is the project's score from 0 to 100 against 1,500 training hits.
  It checks whether each measure lies in the usual range. It cannot say that a
  hit sounds good.
- **Sliders followed** is the rank correlation between the requested and the
  measured value, over all 64 settings.
- With the same seed the WebGPU engine gives the same hit as PyTorch. In half
  precision the difference for a test kick lies 69 dB below the sound, which is the
  rounding of the weights.

## Limits

- Some combinations of sliders hardly exist in real drums, and there the models
  land less exactly.
- Hits are 1.5 seconds long, mono, one at a time.
- Kicks resemble each other slightly more than real kicks do.

## Training data

23,927 one-shot samples from my own collection: kicks, snares and hi-hats. The
record of the collection does not list the source or license of each sample, and
the samples are not published. Near-duplicates and hits from the same sample pack
are not detected. The median result is further from its nearest training hit than
real unseen hits are, so the models do not simply repeat the collection.

## License

The weights are under the MIT license. The decoder started from DAC's, which is
MIT licensed as well. See `LICENSE` and `NOTICE`.
