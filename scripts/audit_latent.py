"""Audit a slider-conditioned generator on hits it never saw, and write blind pairs.

Works on latent candidates and waveform-diffusion checkpoints alike, so the two
approaches answer the same questions with the same targets and seeds:

* unseen targets: ask for the slider values of real *test* hits, then measure
  whether the render has them and how corpus-like it is. The real test hits are
  scored too, which gives the ceiling.
* sweeps: move one slider with the others at their centre; does the sound follow?
* random settings: all sliders set independently, including rare combinations.
* novelty: distance from each render to the nearest *training* hit, next to the
  same distance for real unseen hits. A model that copies would be far closer.

Runs beside the prepared cache, normally through ``scripts/modal_train.py
audit``. Everything here is a measurement; the blind pairs are for the listener.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch
from scipy.stats import spearmanr

from kicks.analysis.benchmark import file_hash
from kicks.analysis.evaluation import analyze_hit, frechet_distance, score_sample
from kicks.analysis.fidelity import level_match
from kicks.audio.constants import AUDIO_LENGTH, SAMPLE_RATE
from kicks.audio.waveform import bandpass
from kicks.data.waveforms import label_waveform, load_hit, peak_normalize
from kicks.instruments import get_profile
from kicks.synthesis.diffusion import slider_targets
from kicks.synthesis.research import ResearchEngine
from kicks.nn.latent import LATE_MS, finish_drums, start_ms
from kicks.training.latent import load_reference
from kicks.training.tracking import attach_report, runs_root

ROOT = Path(__file__).resolve().parents[1]


def load_generator(checkpoint: Path, instrument: str, device: str, steps: int, guidance: float | None, decoder=None):
    """``(model, render, decode, info)`` where render maps raw targets and seeds to peak-normalized audio."""
    meta = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if meta.get("kind") == "latent":
        engine = ResearchEngine(checkpoint, instrument, device=device, codec_checkpoint=decoder)
        scale = float(meta.get("guidance") or 1) if guidance is None else guidance

        @torch.no_grad()
        def render(targets, seeds):
            audio = []
            for i in range(0, len(targets), 8):
                z = engine.model.sample(targets[i:i + 8].to(device), seeds[i:i + 8], steps, guidance=scale)
                audio.append(engine.codec.decode(z)[..., :AUDIO_LENGTH].float().cpu())
            return finish_drums(torch.cat(audio))
        return engine.model, render, lambda z: engine.codec.decode(z)[..., :AUDIO_LENGTH], {"kind": "latent", "steps": steps, "guidance": scale,
                                      "run_id": meta["training"]["run_id"], "steps_trained": meta["steps_trained"]}
    from kicks.config import load_diffusion_from_checkpoint
    from kicks.synthesis.diffusion import sample_hits
    model, meta = load_diffusion_from_checkpoint(str(checkpoint), torch.device(device), get_profile(instrument))
    scale = 1.0 if guidance is None else guidance

    def render(targets, seeds):
        return torch.cat([peak_normalize(sample_hits(model, targets[i:i + 1], count=1, steps=steps, guidance=scale,
                                                     seed=int(seeds[i]), device=torch.device(device))[:, None])
                          for i in range(len(targets))])
    return model, render, None, {"kind": "waveform_diffusion", "steps": steps, "guidance": scale,
                           "run_id": meta.get("training", {}).get("run_id"), "epoch": meta.get("epoch")}


def quantiles(bank: torch.Tensor, rows) -> np.ndarray:
    """Corpus quantile of every raw descriptor value, identical for both model kinds."""
    ordered = np.sort(bank.numpy(), axis=0)
    rows = np.asarray(rows)
    return np.stack([np.searchsorted(ordered[:, i], rows[:, i]) / len(ordered) for i in range(rows.shape[1])], 1)


def measure(audio, profile, reference) -> tuple[np.ndarray, list, list]:
    measured, reports, metrics = [], [], []
    for clip in audio:
        measured.append(label_waveform(clip, profile))
        values = analyze_hit(clip[0].numpy(), profile)
        metrics.append(values)
        if values is not None:
            reports.append(score_sample("hit", values, reference, profile))
    return np.stack(measured), reports, metrics


def summarize(reports, metrics, reference, count) -> dict:
    return {"score": float(np.mean([r.score for r in reports])) if reports else 0.0,
            "pass_rate": sum(r.score >= 70 for r in reports) / count,
            "frechet": frechet_distance(reports, reference) if len(reports) > 1 else None,
            "single_onset": sum(m is not None and m["n_onsets"] <= 1 for m in metrics) / count,
            "noise_floor_db": float(np.median([m["noise_floor_db"] for m in metrics if m is not None])),
            "medians": {k: float(np.median([m[k] for m in metrics if m is not None])) for k in reports[0].metrics} if reports else {},
            # Share of hits whose metric falls outside the corpus range, worst first.
            "outside_corpus": dict(sorted(((k, round(sum(v.key == k and v.symbol != "✓" for r in reports for v in r.verdicts) / count, 3))
                                           for k in (reports[0].metrics if reports else {})), key=lambda item: -item[1]))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--instrument", required=True)
    parser.add_argument("--out", type=Path, required=True, help="report directory, e.g. output/fidelity/<slug>")
    parser.add_argument("--cache", type=Path, default=ROOT / "output/modal/cache")
    parser.add_argument("--test-audio", type=Path, required=True, help="directory holding this instrument's corpus WAVs")
    parser.add_argument("--decoder", default=None, help="latent candidates: use this drum decoder")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--sweep-seeds", type=int, default=6)
    parser.add_argument("--random", type=int, default=32)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--no-attach", action="store_true")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error(f"{args.out} exists; reports are never overwritten")
    started = time.monotonic()
    profile = get_profile(args.instrument)
    cache = args.cache / profile.name
    index = json.loads((cache / "index.json").read_text())
    labels = np.load(cache / "labels.npy")
    folds = np.array(index["folds"])
    reference = load_reference(args.cache, profile.name)
    bank = torch.from_numpy(labels[folds == "train"])
    model, render, decode, info = load_generator(args.checkpoint, profile.name, args.device, args.steps, args.guidance, args.decoder)

    tests = np.random.default_rng(11).permutation(np.flatnonzero(folds == "test"))[:args.count]
    real = torch.stack([load_hit(str(args.test_audio / index["names"][i])) for i in tests])
    targets = torch.from_numpy(labels[tests])
    seeds = [5000 + i for i in range(len(tests))]
    audio = render(targets, seeds)
    measured, reports, metrics = measure(audio, profile, reference)
    _, real_reports, real_metrics = measure(real, profile, reference)
    wanted, got = quantiles(bank, targets.numpy()), quantiles(bank, measured)
    keys = profile.descriptor_keys
    per_slider = {k: float(spearmanr(wanted[:, i], got[:, i]).statistic) for i, k in enumerate(keys)}
    # Some corpus files begin with a pause. Their slider values describe that
    # pause, which a playable render deliberately does not reproduce.
    prompt = np.array([start_ms(hit[0]) <= LATE_MS for hit in real])
    on_time = {k: float(spearmanr(wanted[prompt, i], got[prompt, i]).statistic) for i, k in enumerate(keys)}
    summary = {"generated": summarize(reports, metrics, reference, len(tests)),
               "real_test_hits": summarize(real_reports, real_metrics, reference, len(tests)),
               "slider_correlation": per_slider,
               "slider_correlation_on_time_targets": {**on_time, "mean": float(np.mean(list(on_time.values()))),
                                                      "targets": int(prompt.sum()), "late_targets": int((~prompt).sum())},
               "slider_correlation_mean": float(np.mean(list(per_slider.values()))),
               "slider_error_quantile": float(np.abs(wanted - got).mean())}
    if info["kind"] == "latent":
        # Real hits through encoder and decoder: what the decoder alone costs.
        stored = torch.from_numpy(np.load(cache / "latents.npy", mmap_mode="r")[tests].astype(np.float32))
        with torch.no_grad():
            back = finish_drums(torch.cat([decode(stored[i:i + 8].to(args.device)).cpu() for i in range(0, len(tests), 8)]))
        _, back_reports, back_metrics = measure(back, profile, reference)
        summary["codec_round_trip"] = summarize(back_reports, back_metrics, reference, len(tests))
    print(json.dumps(summary, indent=1), flush=True)

    positions = (0.1, 0.3, 0.5, 0.7, 0.9)
    sweeps = {}
    for i, key in enumerate(keys):
        rows = [[p if j == i else 0.5 for j in range(len(keys))] for p in positions]
        asked = torch.stack([slider_targets(model, row) for row in rows]).repeat(args.sweep_seeds, 1)
        order = [9000 + s for s in range(args.sweep_seeds) for _ in positions]
        found = quantiles(bank, measure(render(asked, order), profile, reference)[0]).reshape(args.sweep_seeds, len(positions), -1)
        others = [j for j in range(len(keys)) if j != i]
        sweeps[key] = {"rises": float((np.diff(found[..., i], axis=1) > 0).mean()),
                       "span": float((found[:, -1, i] - found[:, 0, i]).mean()),
                       "drift_of_others": float(np.abs(found[:, -1][:, others] - found[:, 0][:, others]).mean())}
        print(key, sweeps[key], flush=True)
    summary["sweeps"] = sweeps

    if args.random:
        rows = np.random.default_rng(3).random((args.random, len(keys)))
        asked = torch.stack([slider_targets(model, row) for row in rows])
        clips = render(asked, [12000 + i for i in range(args.random)])
        found, combo_reports, combo_metrics = measure(clips, profile, reference)
        summary["random_settings"] = {**summarize(combo_reports, combo_metrics, reference, args.random),
                                      "slider_error_quantile": float(np.abs(quantiles(bank, found) - quantiles(bank, asked.numpy())).mean())}

    # Loudness-shape fingerprint: log band energies over time, compared by correlation.
    def fingerprint(clips):
        rows = []
        for clip in clips:
            power = torch.stft(clip[0], 1024, 256, window=torch.hann_window(1024), return_complex=True).abs().square()
            bands = torch.stack([b.mean(0) for b in power[1:].split([4, 8, 16, 32, 64, 128, 260])])[:, :128]
            rows.append((bands + 1e-8).log().flatten())
        rows = torch.stack(rows)
        return torch.nn.functional.normalize(rows - rows.mean(1, keepdim=True), dim=1)

    if info["kind"] == "latent":
        train = torch.from_numpy(np.load(cache / "latents.npy", mmap_mode="r")[folds == "train"].astype(np.float32)).flatten(1)
        train = torch.nn.functional.normalize(train, dim=1)
        unseen = torch.from_numpy(np.load(cache / "latents.npy", mmap_mode="r")[tests].astype(np.float32)).flatten(1)
        made = torch.cat([model.sample(targets[i:i + 8].to(args.device), seeds[i:i + 8], args.steps,
                                       guidance=info["guidance"]).cpu() for i in range(0, len(targets), 8)]).flatten(1)
        near = lambda rows: (torch.nn.functional.normalize(rows, dim=1) @ train.T).amax(1)  # noqa: E731
        generated, unseen = near(made), near(unseen)
        summary["novelty"] = {"generated_nearest_training": float(generated.median()), "generated_max": float(generated.max()),
                              "real_unseen_nearest_training": float(unseen.median()), "real_unseen_max": float(unseen.max())}
    alike = fingerprint(audio)
    similarity = (alike @ alike.T)[~torch.eye(len(alike), dtype=torch.bool)]
    truth = fingerprint(real)
    summary["variety"] = {"generated_pair_similarity": float(similarity.mean()),
                          "real_pair_similarity": float((truth @ truth.T)[~torch.eye(len(truth), dtype=torch.bool)].mean())}

    (args.out / "listening").mkdir(parents=True)
    (args.out / "generation").mkdir()
    rng, pairs, generation = random.Random(0), [], []
    for i in range(min(args.pairs, len(tests))):
        ref, gen = level_match(real[i, 0].numpy(), audio[i, 0].numpy())
        name = f"gen_{i + 1:02d}.wav"
        sf.write(args.out / "generation" / name, gen.astype(np.float32), SAMPLE_RATE, subtype="PCM_24")
        a_is, b_is = rng.sample(["reference", "generated"], 2)
        chosen, row = {"reference": ref, "generated": gen}, {"pair": i + 1, "a_is": a_is, "b_is": b_is}
        for letter, kind in (("a", a_is), ("b", b_is)):
            for suffix, clip in (("", chosen[kind]), ("_hf", bandpass(chosen[kind], (2000.0, None)))):
                file = f"pair_{i + 1:02d}_{letter.upper()}{suffix}.wav"
                sf.write(args.out / "listening" / file, clip, SAMPLE_RATE, subtype="PCM_24")
                row[letter + suffix] = file
        pairs.append(row)
        generation.append({"file": name, "score": None, "target": dict(zip(keys, map(float, targets[i]))),
                           "measured": dict(zip(keys, map(float, measured[i])))})
    (args.out / "listening" / "key.json").write_text(json.dumps(pairs, indent=2))
    flat = {"samples": 0, "pairs": len(pairs), "generation_mean_score": summary["generated"]["score"],
            "generation_pass_rate": summary["generated"]["pass_rate"], "real_test_score": summary["real_test_hits"]["score"],
            "slider_correlation": summary["slider_correlation_mean"], "frechet": summary["generated"]["frechet"],
            "seconds": time.monotonic() - started}
    report = {"instrument": profile.name, "method": "unseen_target_generation_ab_v1", "held_out": False,
              "hit_origin": "real hits of the unseen test fold whose slider values were requested; a generation comparison, not a reconstruction",
              "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": file_hash(args.checkpoint),
              "run_id": info["run_id"], "vocoder": None, "generator": info, "created_at": datetime.now(timezone.utc).isoformat(),
              "audit": summary, "summary": flat, "samples": [], "generation": generation}
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    run = runs_root() / str(info["run_id"])
    if not args.no_attach and (run / "run.json").is_file():
        attach_report(run, "fidelity", args.out / "report.json", flat, note="Unseen-target audit and blind pairs; proxies until someone listens.")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
