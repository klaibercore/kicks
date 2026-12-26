"""Turn the WAV corpora into one training cache shared by every latent job.

``python -m kicks.training.prepare --data /corpus --dac weights.pth --out CACHE``

Per instrument: preprocessed audio (int16), descriptor labels, corpus metric
rows for scoring, a duplicate-safe split and the frozen drum-codec latents.
Loading 24,000 WAVs once on CPU workers is cheaper than once per GPU job.

The split is decided by each file's content hash, so byte-identical copies stay
in one fold. It does not detect near-duplicates or shared sample packs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ..analysis.evaluation import analyze_hit
from ..audio.constants import AUDIO_LENGTH, SAMPLE_RATE
from ..data.waveforms import PREPROCESSING, label_waveform, load_hit
from ..instruments import get_profile
from ..nn.latent import CODEC_KIND, DAC_CHANNELS, DrumCodec

INSTRUMENTS = ("kick", "snare", "hihat")
CACHE_VERSION = "drum_latents_v1"
#: Percent of content hashes held out. Validation picks checkpoints; test is
#: only read by the final audit.
VALIDATION_PERCENT, TEST_PERCENT = 5, 3
REFERENCE_HITS = 1500


def fold(digest: str) -> str:
    bucket = int(digest[:8], 16) % 100
    if bucket < VALIDATION_PERCENT:
        return "validation"
    return "test" if bucket < VALIDATION_PERCENT + TEST_PERCENT else "train"


def _one(task):
    path, instrument, measure = task
    torch.set_num_threads(1)
    profile = get_profile(instrument)
    audio = load_hit(path)
    if audio is None or float(audio.abs().max()) <= 0 or not torch.isfinite(audio).all():
        return None
    labels = label_waveform(audio, profile)
    if not np.isfinite(labels).all():
        return None
    metrics = analyze_hit(audio[0].numpy(), profile) if measure else None
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    pcm = np.round(audio[0].numpy() * 32767).astype(np.int16)
    return os.path.basename(path), digest, pcm, labels.astype(np.float32), metrics


def cache_audio(data: Path, out: Path, instrument: str, workers: int, limit: int | None = None) -> dict:
    profile = get_profile(instrument)
    paths = sorted((data / profile.paths.corpus_name).glob("*.wav"))[:limit]
    if not paths:
        raise FileNotFoundError(f"no {instrument} WAVs under {data}")
    chosen = set(np.random.default_rng(42).permutation(len(paths))[:REFERENCE_HITS * 2].tolist())
    tasks = [(str(p), instrument, i in chosen) for i, p in enumerate(paths)]
    rows, reference = [], {}
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        for row in pool.map(_one, tasks, chunksize=32):
            if row is not None:
                rows.append(row)
    folds = [fold(r[1]) for r in rows]
    counted = 0
    for row, part in zip(rows, folds):
        if row[4] is None or part != "train" or counted >= REFERENCE_HITS:
            continue
        counted += 1
        for key, value in row[4].items():
            reference.setdefault(key, []).append(float(value))
    directory = out / instrument
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "audio.npy", np.stack([r[2] for r in rows]))
    np.save(directory / "labels.npy", np.stack([r[3] for r in rows]))
    (directory / "reference.json").write_text(json.dumps({
        "instrument": instrument, "n_files": counted, "split": "train", "metrics": reference}))
    index = {"instrument": instrument, "descriptors": profile.descriptor_keys, "preprocessing": PREPROCESSING,
             "sample_rate": SAMPLE_RATE, "length": AUDIO_LENGTH, "unreadable": len(paths) - len(rows),
             "names": [r[0] for r in rows], "sha256": [r[1] for r in rows], "folds": folds}
    (directory / "index.json").write_text(json.dumps(index))
    counts = {name: folds.count(name) for name in ("train", "validation", "test")}
    return {"hits": len(rows), "unique": len(set(index["sha256"])), "unreadable": index["unreadable"], **counts}


def load_audio(cache: Path, instrument: str, indices) -> torch.Tensor:
    pcm = np.load(cache / instrument / "audio.npy", mmap_mode="r")[np.asarray(indices)]
    return torch.from_numpy(pcm.astype(np.float32) / 32767)[:, None]


def fold_indices(cache: Path, instrument: str, name: str) -> np.ndarray:
    index = json.loads((cache / instrument / "index.json").read_text())
    return np.flatnonzero(np.array(index["folds"]) == name)


@torch.no_grad()
def fit_bottleneck(dac_model, cache: Path, channels: int, device, hits: int = 1200) -> tuple[DrumCodec, dict]:
    """Linear map from DAC's encoder output onto its quantizer's own subspace."""
    encoded, quantized, active = [], [], []
    for instrument in INSTRUMENTS:
        chosen = np.random.default_rng(7).permutation(fold_indices(cache, instrument, "train"))[:hits]
        for start in range(0, len(chosen), 16):
            audio = load_audio(cache, instrument, np.sort(chosen[start:start + 16])).to(device)
            z = dac_model.encoder(audio)
            zq = dac_model.quantizer(z)[0]
            energy = audio.reshape(len(audio), -1, 512).square().mean(-1).sqrt()
            encoded.append(z.transpose(1, 2).reshape(-1, DAC_CHANNELS))
            quantized.append(zq.transpose(1, 2).reshape(-1, DAC_CHANNELS))
            active.append((energy > 3e-4).reshape(-1))
    z, zq, active = torch.cat(encoded), torch.cat(quantized), torch.cat(active)
    # Most of a one-shot's window is digital silence; keep a tenth of it so the
    # fit describes sound without forgetting what silence looks like.
    keep = active | (torch.rand(len(active), generator=torch.Generator().manual_seed(0)).to(device) < 0.1)
    z, zq = z[keep].double(), zq[keep].double()
    mean = zq.mean(0)
    values, vectors = torch.linalg.eigh((zq - mean).T @ (zq - mean) / len(zq))
    basis = vectors[:, -channels:].flip(1)                       # (1024, channels), strongest first
    target = (zq - mean) @ basis
    inputs = torch.cat((z, torch.ones(len(z), 1, device=device, dtype=z.dtype)), 1)
    gram = inputs.T @ inputs
    ridge = 1e-6 * gram.diagonal().mean() * torch.eye(len(gram), device=device, dtype=gram.dtype)
    weights = torch.linalg.solve(gram + ridge, inputs.T @ target)
    predicted = inputs @ weights
    scale = predicted.std(0).clamp_min(1e-4)
    center = predicted.mean(0)
    codec = DrumCodec(channels).to(device)
    codec.encoder.load_state_dict(dac_model.encoder.state_dict())
    codec.decoder.load_state_dict(dac_model.decoder.state_dict())
    codec.project.copy_((weights[:-1] / scale).T)
    codec.offset.copy_((weights[-1] - center) / scale)
    codec.expand.weight.copy_((basis * scale)[..., None])
    codec.expand.bias.copy_(mean + basis @ center)
    explained = float(1 - (predicted - target).square().sum() / (target - target.mean(0)).square().sum())
    return codec.eval(), {
        "frames": len(z), "subspace_variance_kept": float(values[-channels:].sum() / values.sum()),
        "linear_fit_r2": explained, "scale_first_last": [float(scale[0]), float(scale[-1])]}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--dac", required=True, help="matched DAC 44.1 kHz weights")
    parser.add_argument("--out", required=True)
    parser.add_argument("--channels", type=int, default=72)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    out, data = Path(args.out), Path(args.data)
    if (out / "cache.json").exists():
        raise SystemExit(f"{out} is already prepared")
    started = time.time()
    summary = {"version": CACHE_VERSION, "channels": args.channels, "instruments": {}}
    for instrument in INSTRUMENTS:
        summary["instruments"][instrument] = cache_audio(data, out, instrument, args.workers, args.limit)
        print(instrument, summary["instruments"][instrument], f"{time.time() - started:.0f}s", flush=True)

    import dac

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = dac.DAC.load(args.dac).eval().to(device).requires_grad_(False)
    dac_sha = hashlib.sha256(Path(args.dac).read_bytes()).hexdigest()
    codec, fit = fit_bottleneck(model, out, args.channels, device)
    summary["bottleneck"] = fit
    print("bottleneck", fit, flush=True)
    for instrument in INSTRUMENTS:
        count = len(np.load(out / instrument / "audio.npy", mmap_mode="r"))
        latents = np.empty((count, args.channels, AUDIO_LENGTH // 512), dtype=np.float16)
        for start in range(0, count, 32):
            rows = np.arange(start, min(count, start + 32))
            latents[rows] = codec.encode(load_audio(out, instrument, rows).to(device)).cpu().numpy()
        np.save(out / instrument / "latents.npy", latents)
        print(instrument, "latents", latents.shape, "std", float(latents.astype(np.float32).std()),
              "max", float(np.abs(latents).max()), flush=True)
    torch.save({"model_kind": CODEC_KIND, "channels": args.channels, "sample_rate": SAMPLE_RATE,
                "decoder": codec.decoder_state(),
                "encoder": {k: v.cpu() for k, v in codec.encoder.state_dict().items()},
                "steps_trained": 0, "dac_sha256": dac_sha, "bottleneck": fit}, out / "codec_base.pth")
    summary.update(dac_sha256=dac_sha, seconds=time.time() - started)
    (out / "cache.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
