# How the drums were made

Written 26 December 2026. This is the record of how the kick, snare and hi-hat
models in the studio's **Latent diffusion** engine were trained, what was
compared, what went wrong, and what is still open.

**Result:** three slider-controlled models that render a hit in about 1.5 seconds
on the GPU of an 8 GB M1 (2.2 to 2.5 seconds on its CPU, with the same sound). On slider settings taken from hits they never saw, the
automatic likeness score matches real unseen hits. All cloud work cost $13.35.

**Not established:** nobody has judged the sound in a blind test. Every number
here is a measurement, not a listening result. Eight blind pairs per model are
waiting in the dashboard's Listening lab.

## The approach

Two approaches were trained at the same time on the same 23,927 samples.

1. **Latent diffusion (used).** A pretrained audio encoder turns each hit into
   128 short frames of 72 numbers. A transformer learns to write such frames
   from noise while following five sliders. A decoder turns the frames into sound.
2. **Waveform diffusion (compared).** The existing U-Net writes the 65,536
   samples directly. It was trained on kicks and snares here; the hi-hat model
   is the 200-epoch run from September.

Latent diffusion went first because a frame sequence is 7 times smaller than
the waveform, so a model can be larger and still train for under a dollar.

### Drum codec

- **Encoder:** the encoder of [DAC](https://github.com/descriptinc/descript-audio-codec)
  (44.1 kHz, 8 kbps weights, MIT licensed), frozen.
- **Bottleneck:** a fixed linear map onto the 72 dimensions DAC's own quantizer
  uses. The latents are continuous; nothing is rounded to a codebook.
- **Decoder:** DAC's decoder, fine-tuned on all three drums for 14,000 steps with
  a seven-window log-mel loss, a waveform loss below about 300 Hz, and DAC's
  critics.

Because the encoder never changes, the decoder and the three drum models could
train in parallel. Error on held-out hits (seven-window log-mel distance):

| | Untouched DAC | Tuned decoder |
|---|---|---|
| Kick | 0.277 | **0.099** |
| Snare | 0.394 | **0.189** |
| Hi-hat | 0.489 | **0.270** |

### Slider-controlled model

One 33-million-parameter transformer per drum (12 layers, width 384), trained by
flow matching for 30,000 steps at batch 128. Two choices matter for control:

- **Sliders enter as corpus quantiles.** Decay is very unevenly spread; as a
  quantile it uses the whole slider.
- **Each slider is dropped on its own** in 10 % of training examples, and all of
  them in another 10 %. That allows guidance at sampling (1.5 is used) and
  leaves any subset of sliders free.

The checkpoint with the lowest validation loss is used: step 20,500 for kicks,
20,000 for snares, 13,500 for hi-hats. Hi-hats overfit after that.

### One finishing path

`finish_drums()` is the last step everywhere: fade the decoder's edge burst,
scale to the training peak, gate the tail to silence with the project's vocoder
gate, and trim hits that begin more than 10 ms late.

## Measurements

`scripts/audit_latent.py` asks each model for the slider values of 64 real hits
from the test fold, which no latent model trained on or was selected with.

| | Likeness (real hits) | Sliders followed | Distance to corpus (real hits) | Tail floor |
|---|---|---|---|---|
| **Kick, latent** | **98.2** (95.9) | **0.91** | **5.7** (0.8) | silent |
| Kick, waveform | 80.1 | 0.71 | 23.4 | −46 dB |
| **Snare, latent** | **97.7** (97.6) | **0.92** | **1.1** (0.9) | silent |
| Snare, waveform | 80.7 | 0.79 | 13.4 | −48 dB |
| **Hi-hat, latent** | **96.0** (96.3) | **0.95** | **0.9** (1.8) | silent |
| Hi-hat, waveform | 78.5 | 0.86 | 6.3 | −49 dB |

- **Likeness** is the project's 0 to 100 score against 1,500 training hits. It
  checks whether each metric lies in the corpus range. It cannot say that a hit
  sounds good, and beating the real hits only means fewer outliers.
- **The tail gate is worth about 13 points of it.** Ungated, the decoder's residue
  sits near −84 dB. That is inaudible, but the corpus ends in digital silence and
  the metric fails anything else. The waveform models' floor is far above the
  gate's −70 dB threshold, so the same gate would not change them.
- **Sliders followed** is the rank correlation between requested and measured
  values on targets that start on time. Including the 2 to 5 targets per drum
  whose original file begins with a pause, it is 0.87, 0.92 and 0.91.
- **Distance** is a Fréchet distance in metric space. The kick value is mostly the
  decoder: real kicks sent through it alone already measure 5.1. Band by band the
  two inspected kicks were within about 3 dB of the original; the difference sits
  in near-silence after the hit, where some metrics are very sensitive.
- **Random settings** of all five sliders at once score 98.1, 98.1 and 98.7.
  Sliders land less exactly there: 0.10, 0.14 and 0.16 of the corpus range off
  on average, because some combinations hardly exist in real drums.
- **Not copies:** the median render is further from its nearest training hit than
  real unseen hits are (latent similarity 0.50, 0.37, 0.39 against 0.60, 0.53, 0.49).

The waveform models' own random split overlaps the test fold, which can only
flatter them.

## What went wrong

- **The first decoder saturated within 500 steps.** It ran in bfloat16, which
  leaves about 8 bits for a sample, and its gradient limit never acted. The second
  run used full precision, a limit relative to its own typical gradient, critics
  that fade in, and an automatic stop. Cost of the mistake: $0.26.
- **The likeness curve in the training dashboard reads low** (83 to 87) for the
  same reason: the in-training check decoded in bfloat16 without the gate.
- **Silence scored differently per computer.** −120 dB differs in its last digits
  between processors and was compared exactly. Fixed with a tolerance.
- **The studio and the audit finished audio differently** at first, so the studio
  scored lower than the audit. That is why there is now a single finishing path.
- **"Likeness %" was wrong in the first checkpoints.** The corpus statistics were
  stored with each metric sorted separately. The rows were corrected in the three
  files; weights are unchanged and the original checksum is kept in
  `corrected_from`. The audit reports name that original checksum.

## Data and split

- The local `corpus_ids.json` was missing in this checkout. It was rebuilt by
  hashing the WAVs on Modal, with the owner's approval. The uploaded files were
  last modified before the September verification against the original record.
  The rebuilt file proves that content is unchanged from now on. **It does not
  contain original filenames, sources or licenses.** If a backup of the original
  exists, restore it.
- The split follows each file's content hash: 92 % training, 5 % validation, 3 %
  test. The 1,636 byte-identical copies (nearly all kicks) stay in one fold. Near-duplicates
  and hits from the same sample pack are not detected.

## Cost

| Job | GPU | Time | Cost |
|---|---|---|---|
| Three latent models | A10 | 3 × 44 min | $2.76 |
| Drum decoder | A100 40 GB | 78 min | $3.30 |
| Two waveform models | A100 40 GB | 43 + 46 min training, plus loading | $5.23 |
| Audits | A10 | | $1.22 |
| Cache, pilots, tests, stopped decoder | mixed | | $0.84 |

## Run it

```bash
uv run kicks serve --backend latent --neural-root models/experiments/latent-v1
uv run kicks dashboard --modal
```

The studio uses CUDA when present, then Apple's GPU, then the CPU. The first command serves `{kick,snare,hihat}-latent/best.pth` and the shared
`drum-decoder/decoder.pth`. These files are local and not in Git. The second opens
the dashboard and mirrors every launched Modal job while it runs.

To publish them for the browser, write the web files, look at the folder, then
upload it. The weights are MIT licensed, and the card is `docs/model-card.md`:

```bash
uv run python scripts/export_web.py --root models/experiments/latent-v1 --out output/web/kicks-latent
hf upload thepaul/kicks-latent output/web/kicks-latent
```

Training it again, one reviewed step at a time (see the
[Modal runbook](modal-training.md)):

```bash
uv run --script scripts/modal_train.py verify --confirm-cloud
uv run --script scripts/modal_train.py prepare --confirm-cloud
uv run --script scripts/modal_train.py launch --confirm-cloud --trainer latent \
  --instrument snare --gpu A10 --timeout-hours 1.3 --job-id snare-latent-2 \
  --model-dir models/experiments/latent-v2/snare-latent \
  --run-name "snare · latent v2" --intent "…" --hypothesis "…" --success-criteria "…" \
  -- --steps 20000 --max-minutes 60
uv run --script scripts/modal_train.py audit --confirm-cloud \
  --decoder models/experiments/latent-v1/drum-decoder-2/decoder.pth \
  --candidate snare-v2=snare:models/experiments/latent-v2/snare-latent/best.pth -- --steps 10
```

## Next steps

1. Judge the blind pairs in the Listening lab. This decides whether the sound is
   good; nothing above can.
2. If kicks lack variety, train them on unique files only. Their renders resemble
   each other slightly more than real kicks do (0.73 against 0.67).
3. If hi-hat attack feels loose, look there first: raising the slider raised the
   measured value in only 75 % of steps, the weakest of all fifteen sliders.
