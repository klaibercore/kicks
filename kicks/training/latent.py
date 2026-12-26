"""Train the drum decoder and the slider-conditioned latent priors.

Both read the cache written by :mod:`kicks.training.prepare`, write the normal
dashboard record, save listenable WAVs into the run directory while they train
and stop at a wall-clock budget. A history row is one *interval* of optimizer
steps, not a pass over the corpus; ``steps`` carries the real count.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

from ..analysis.evaluation import analyze_hit, frechet_distance, reference_from_rows, score_sample
from ..audio.constants import AUDIO_LENGTH, SAMPLE_RATE
from ..data.waveforms import PREPROCESSING, TARGET_PEAK, label_waveform
from ..instruments import get_profile
from ..nn.latent import CODEC_KIND, HOP, DrumCodec, LatentDenoiser, finish_drums, latent_space_id, load_drum_codec
from .prepare import INSTRUMENTS, fold_indices, load_audio
from .tracking import TrainingRun, runs_root

CHECKPOINT_KIND = "drum_research_v1"
MEL_WINDOWS = ((32, 5), (64, 10), (128, 20), (256, 40), (512, 80), (1024, 160), (2048, 320))
#: Same scale as DAC's recipe: spectrogram distance first, critics second.
WEIGHTS = {"mel": 15.0, "low": 10.0, "feature": 2.0, "adversarial": 1.0}


def low_distance(predicted, reference):
    """Waveform L1 below roughly 300 Hz, where a kick's phase and pitch are audible."""
    return F.l1_loss(F.avg_pool1d(predicted, 64, 16), F.avg_pool1d(reference, 64, 16))


class MelDistance(torch.nn.Module):
    """L1 between log-mels at seven window sizes, from clicks to low bodies."""

    def __init__(self):
        super().__init__()
        from torchaudio.transforms import MelSpectrogram
        self.mels = torch.nn.ModuleList(
            MelSpectrogram(SAMPLE_RATE, n_fft=w, hop_length=w // 4, n_mels=n, power=1.0,
                           norm="slaney", mel_scale="slaney") for w, n in MEL_WINDOWS)

    def forward(self, predicted, reference):
        with torch.autocast(predicted.device.type, enabled=False):
            a, b = predicted.float()[:, 0], reference.float()[:, 0]
            return sum(F.l1_loss(mel(a).clamp_min(1e-5).log10(), mel(b).clamp_min(1e-5).log10())
                       for mel in self.mels)


def execution_context() -> dict | None:
    encoded = os.environ.get("KICKS_TRAINING_CONTEXT")
    return json.loads(encoded) if encoded else None


def common_config(cache: Path, instruments, device) -> dict:
    """Identity shared by both trainers: which hits, which split, which machine."""
    digest = hashlib.sha256()
    for name in instruments:
        index = json.loads((cache / name / "index.json").read_text())
        digest.update(json.dumps([name, index.get("sha256"), index["folds"]]).encode())
    on_gpu = torch.device(device).type == "cuda"
    return {"model_kind": CHECKPOINT_KIND, "split_fingerprint": digest.hexdigest(), "runtime": {
        "torch": torch.__version__, "accelerator": {"name": torch.cuda.get_device_name() if on_gpu else str(device)}},
        "execution": execution_context()}


def write_samples(run: TrainingRun, step: int, clips: list[dict]) -> None:
    """Save clips under the run so the dashboard can play them while it trains.

    ``clips`` holds ``{"name", "audio", ...labels}``; the manifest is replaced
    atomically after the WAVs exist, so a reader never sees a missing file.
    """
    directory = run.directory / "samples"
    directory.mkdir(exist_ok=True)
    manifest = directory / "samples.json"
    sets = json.loads(manifest.read_text()) if manifest.exists() else []
    rows = []
    for clip in clips:
        name = f"step{step:06d}_{clip['name']}.wav"
        sf.write(directory / name, np.clip(clip["audio"], -1, 1), SAMPLE_RATE, subtype="PCM_16")
        rows.append({"file": name, **{k: v for k, v in clip.items() if k != "audio"}})
    sets = [s for s in sets if s["steps"] != step] + [{"steps": step, "clips": rows}]
    temporary = directory / ".samples.json.tmp"
    temporary.write_text(json.dumps(sets, indent=1))
    temporary.replace(manifest)


def save_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _lr(step: int, steps: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))


class Average:
    """Exponential moving average of the parameters; evaluated and saved."""

    def __init__(self, model, decay, twin=None):
        # DAC's weight-normalized layers cannot be deep-copied; pass a second instance.
        twin = copy.deepcopy(model) if twin is None else twin
        self.model, self.decay, self.count = twin.eval().requires_grad_(False), decay, 0

    @torch.no_grad()
    def update(self, model):
        self.count += 1
        decay = min(self.decay, (1 + self.count) / (10 + self.count))
        ours, theirs = list(self.model.parameters()), list(model.parameters())
        torch._foreach_lerp_(ours, theirs, 1 - decay)


# ---------------------------------------------------------------------------
# Drum decoder
# ---------------------------------------------------------------------------

def train_decoder(cache, *, out, steps=20000, batch_size=16, learning_rate=5e-5, interval=500,
                  max_minutes=120.0, seed=42, latent_noise=0.1, crop_frames=64, critic_start=0,
                  source=None, dac_weights=None, device="cuda", run_name=None, intent="", hypothesis="",
                  success_criteria="", runs_dir=None) -> dict:
    """Fine-tune only the decoder: fixed latents in, drums out."""
    from dac.model.discriminator import Discriminator

    cache, out = Path(cache), Path(out)
    if out.exists():
        raise FileExistsError(f"candidate output must be new: {out}")
    torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    base = cache / "codec_base.pth"
    codec = load_drum_codec(source or base, device)
    original = load_drum_codec(base, device)
    trainable = [codec.expand, codec.decoder]
    for module in trainable:
        module.requires_grad_(True)
    codec.train()
    critic = Discriminator(sample_rate=SAMPLE_RATE).to(device)
    distance = MelDistance().to(device)
    parameters = [p for m in trainable for p in m.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, betas=(0.8, 0.99), weight_decay=1e-3)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=learning_rate, betas=(0.8, 0.99), weight_decay=1e-3)

    audio, latents, held = [], [], {}
    for name in INSTRUMENTS:
        rows = fold_indices(cache, name, "train")
        stored = np.load(cache / name / "latents.npy", mmap_mode="r")
        audio.append(torch.from_numpy(np.load(cache / name / "audio.npy", mmap_mode="r")[rows].copy()))
        latents.append(torch.from_numpy(stored[rows].copy()))
        chosen = np.sort(np.random.default_rng(3).permutation(fold_indices(cache, name, "validation"))[:64])
        held[name] = (load_audio(cache, name, chosen).to(device), torch.from_numpy(stored[chosen].copy()).float().to(device))
    sizes = [len(a) for a in audio]
    config = {
        "instrument": "drums", "backend": "drum_decoder", "device": str(device), "epochs": math.ceil(steps / interval),
        "max_steps": steps, "steps_per_epoch": interval, "batch_size": batch_size, "learning_rate": learning_rate,
        "optimizer": "AdamW", "seed": seed, "corpus_samples": sum(sizes) + sum(len(v[0]) for v in held.values()),
        "train_samples": sum(sizes), "val_samples": sum(len(v[0]) for v in held.values()),
        "parameters": sum(p.numel() for p in parameters), "latent_noise": latent_noise, "crop_frames": crop_frames,
        "objective": "15 multi-window log-mel L1 + 10 low-band waveform L1 + 2 feature matching + adversarial",
        "validation_objective": "multi-window log-mel L1 on whole held-out hits", "preprocessing": PREPROCESSING,
        "checkpoint": str(out / "decoder.pth"), "source_checkpoint": str(source) if source else "DAC 44.1 kHz decoder",
        "max_minutes": max_minutes, **common_config(cache, INSTRUMENTS, device)}
    run = TrainingRun(runs_root(runs_dir), config, name=run_name, notes={
        "objective": intent, "hypothesis": hypothesis, "success_criteria": success_criteria})
    out.mkdir(parents=True)
    average = Average(codec, 0.999, twin=load_drum_codec(source or base, device))
    generator = np.random.default_rng(seed + 1)
    amp = dict(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda")

    def batch():
        x, u = [], []
        for _ in range(batch_size):
            which = int(generator.integers(len(sizes)))          # drums weighted equally, not by corpus size
            row = int(generator.integers(sizes[which]))
            # Attack-first crops most of the time: that is where a drum lives.
            start = 0 if generator.random() < 0.6 else int(generator.integers(AUDIO_LENGTH // HOP - crop_frames + 1))
            x.append(audio[which][row, start * HOP:(start + crop_frames) * HOP])
            u.append(latents[which][row, :, start:start + crop_frames])
        return (torch.stack(x).to(device).float() / 32767)[:, None], torch.stack(u).to(device).float()

    @torch.no_grad()
    def validate(model):
        result, lows = {}, {}
        for name, (x, u) in held.items():
            total = low = 0.0
            for i in range(0, len(x), 16):
                y = model.decode(u[i:i + 16])
                total += float(distance(y.float(), x[i:i + 16])) * len(x[i:i + 16])
                low += float(low_distance(y.float(), x[i:i + 16])) * len(x[i:i + 16])
            result[f"val_mel_{name}"] = total / len(x)
            lows[f"val_low_{name}"] = low / len(x)
        return {"val_loss": sum(result.values()) / len(result), **result, **lows}

    @torch.no_grad()
    def listen(model, step):
        clips = []
        for name, (x, u) in held.items():
            for i in range(2):
                clips.append({"name": f"{name}{i}_model", "label": f"{name} {i + 1}", "role": "model",
                              "audio": model.decode(u[i:i + 1]).float()[0, 0].cpu().numpy()})
                if step == 0:
                    clips.append({"name": f"{name}{i}_reference", "label": f"{name} {i + 1}", "role": "reference",
                                  "audio": x[i, 0].cpu().numpy()})
        write_samples(run, step, clips)

    def save(name, step, value):
        save_checkpoint(out / name, {
            "model_kind": CODEC_KIND, "channels": codec.channels, "sample_rate": SAMPLE_RATE,
            "decoder": average.model.decoder_state(), "steps_trained": step, "validation_mel": value,
            "training": {"run_id": run.id, "seed": seed, "learning_rate": learning_rate, "latent_noise": latent_noise}})

    @torch.no_grad()
    def native_dac():
        """What the untouched codec, quantizer included, does to the same hits."""
        import dac
        native = dac.DAC.load(str(dac_weights)).eval().to(device)
        errors = {}
        for name, (x, _) in held.items():
            parts = [native.decode(native.encode(x[i:i + 16])[0]) for i in range(0, len(x), 16)]
            errors[name] = float(np.mean([float(distance(p.float(), x[i * 16:i * 16 + 16])) for i, p in enumerate(parts)]))
        return errors

    started, step, best, typical, skipped = time.monotonic(), 0, float("inf"), 0.0, 0
    try:
        if dac_weights:
            run.record["config"]["native_dac_error"] = native_dac()
            print("native DAC", run.record["config"]["native_dac_error"], flush=True)
        baseline = validate(original)
        run.epoch({"epoch": 0, "steps": 0, "train_loss": None, **baseline})
        listen(original, 0)
        print("baseline", baseline, flush=True)
        while step < steps:
            began, sums, count = time.monotonic(), {}, 0
            while step < steps and count < interval:
                rate = _lr(step, steps, learning_rate, 200)
                for group in (*optimizer.param_groups, *critic_optimizer.param_groups):
                    group["lr"] = rate
                x, u = batch()
                # Diffusion never lands exactly on an encoder latent; teach the
                # decoder that a small miss still means the same drum.
                level = latent_noise * torch.rand(len(u), 1, 1, device=device)
                # Full precision here: bfloat16 leaves 8 bits for a sample, which is an
                # audible noise floor and a poisoned gradient in every quiet tail.
                y = codec.decode(u + level * torch.randn_like(u))
                adversarial = step >= critic_start
                if adversarial:
                    with torch.autocast(**amp):
                        fake, real = critic(y.detach()), critic(x)
                        critic_loss = sum(f[-1].float().square().mean() + (1 - r[-1].float()).square().mean()
                                          for f, r in zip(fake, real))
                    critic_optimizer.zero_grad(set_to_none=True)
                    critic_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 10)
                    critic_optimizer.step()
                    sums["critic_loss"] = sums.get("critic_loss", 0) + critic_loss.detach()
                mel = distance(y, x)
                low = low_distance(y, x)
                loss = WEIGHTS["mel"] * mel + WEIGHTS["low"] * low
                sums["train_low"] = sums.get("train_low", 0) + low.detach()
                if adversarial:
                    critic.requires_grad_(False)
                    with torch.autocast(**amp):
                        fake = critic(y)
                        with torch.no_grad():
                            real = critic(x)
                        feature = sum(F.l1_loss(a.float(), b.float()) for f, r in zip(fake, real)
                                      for a, b in zip(f[:-1], r[:-1]))
                        fool = sum((1 - f[-1].float()).square().mean() for f in fake)
                    critic.requires_grad_(True)
                    # Untrained critics give noise, not advice: fade them in.
                    ramp = min(1.0, (step - critic_start) / 1000)
                    loss = loss + ramp * (WEIGHTS["feature"] * feature + WEIGHTS["adversarial"] * fool)
                    sums["feature_loss"] = sums.get("feature_loss", 0) + feature.detach()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                # Limit spikes relative to this run's own typical gradient; a fixed
                # ceiling either never acts or acts on every step.
                norm = torch.nn.utils.clip_grad_norm_(parameters, 2 * typical if typical else float("inf"))
                if not torch.isfinite(norm):
                    optimizer.zero_grad(set_to_none=True)
                    skipped += 1
                else:
                    typical = min(float(norm), 2 * typical) * 0.02 + typical * 0.98 if typical else float(norm)
                    optimizer.step()
                average.update(codec)
                sums["train_loss"] = sums.get("train_loss", 0) + loss.detach()
                sums["train_mel"] = sums.get("train_mel", 0) + mel.detach()
                step += 1
                count += 1
                if step % 25 == 0:
                    if not torch.isfinite(sums["train_loss"]):
                        raise FloatingPointError("training loss became non-finite")
                    run.progress(phase="training", epoch=math.ceil(step / interval), batch=count, batches=interval, steps=step)
                    if (time.monotonic() - started) / 60 > max_minutes:
                        break
            values = validate(average.model)
            row = {"epoch": math.ceil(step / interval), "steps": step, **{k: float(v) / count for k, v in sums.items()},
                   **values, "gradient_norm": typical, "skipped_steps": skipped, "learning_rate": rate, "epoch_seconds": time.monotonic() - began}
            run.epoch(row)
            print(json.dumps(row), flush=True)
            if values["val_loss"] > 2 * baseline["val_loss"]:
                raise RuntimeError("the decoder diverged; stopping instead of spending the budget")
            if values["val_loss"] < best:
                best = values["val_loss"]
            # The adversarial decoder keeps gaining texture after the mel error
            # levels off, so the latest average is the artifact, not the lowest.
            save("decoder.pth", step, values["val_loss"])
            if row["epoch"] % 4 == 0 or step >= steps:
                listen(average.model, step)
            if (time.monotonic() - started) / 60 > max_minutes:
                break
        listen(average.model, step)
        run.finish()
    except BaseException as error:
        run.finish("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", f"{type(error).__name__}: {error}")
        raise
    return {"checkpoint": str(out / "decoder.pth"), "run_id": run.id, "steps": step, "best_validation_mel": best}


# ---------------------------------------------------------------------------
# Latent prior
# ---------------------------------------------------------------------------

@torch.no_grad()
def render_latents(codec: DrumCodec, latents: torch.Tensor, batch: int = 32) -> torch.Tensor:
    pieces = []
    for i in range(0, len(latents), batch):
        pieces.append(codec.decode(latents[i:i + batch].float())[..., :AUDIO_LENGTH])
    return finish_drums(torch.cat(pieces), TARGET_PEAK).cpu()


def judge(audio: torch.Tensor, targets: torch.Tensor, model: LatentDenoiser, reference, profile) -> tuple[dict, np.ndarray]:
    """Control accuracy and corpus-likeness of rendered hits; proxies, not listening."""
    measured = np.stack([label_waveform(a, profile) for a in audio])
    as_quantile = lambda rows: model.quantile(torch.as_tensor(rows, dtype=torch.float32,  # noqa: E731
                                                              device=model.label_quantiles.device)).cpu().numpy()
    wanted, got = as_quantile(targets.cpu()), as_quantile(measured)
    scale = model.label_std.cpu().numpy()
    result = {"control_mae": float((np.abs(measured - targets.cpu().numpy()) / scale).mean()),
              "control_quantile_error": float(np.abs(got - wanted).mean())}
    correlation = [float(spearmanr(wanted[:, i], got[:, i]).statistic) for i in range(wanted.shape[1])]
    result["control_correlation"] = float(np.nanmean(correlation))
    result.update({f"control_{key}": value for key, value in zip(profile.descriptor_keys, correlation)})
    reports = []
    for clip in audio:
        metrics = analyze_hit(clip[0].numpy(), profile)
        if metrics is not None:
            reports.append(score_sample("generated", metrics, reference, profile))
    result["corpus_score"] = float(np.mean([r.score for r in reports])) if reports else 0.0
    result["corpus_score_pass"] = sum(r.score >= 70 for r in reports) / len(audio)
    result["frechet"] = frechet_distance(reports, reference) if len(reports) > 1 else None
    return result, measured


def load_reference(cache: Path, instrument: str):
    data = json.loads((Path(cache) / instrument / "reference.json").read_text())
    return reference_from_rows({k: np.array(v) for k, v in data["metrics"].items()}, data["n_files"], get_profile(instrument))


def train_latent(cache, instrument, *, out, codec=None, steps=30000, batch_size=128, learning_rate=2e-4,
                 interval=500, listen_every=4, max_minutes=120.0, seed=42, width=384, layers=12, heads=6,
                 dropout=0.1, slider_dropout=0.1, free_dropout=0.1, guidance=1.5, eval_hits=64, eval_steps=20,
                 device="cuda", run_name=None, intent="", hypothesis="", success_criteria="", runs_dir=None) -> dict:
    cache, out = Path(cache), Path(out)
    if out.exists():
        raise FileExistsError(f"candidate output must be new: {out}")
    profile = get_profile(instrument)
    instrument = profile.name
    index = json.loads((cache / instrument / "index.json").read_text())
    if index["descriptors"] != profile.descriptor_keys:
        raise ValueError("the cache was prepared for different sliders")
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    labels = torch.from_numpy(np.load(cache / instrument / "labels.npy"))
    stored = np.load(cache / instrument / "latents.npy", mmap_mode="r")
    train_rows, val_rows = (fold_indices(cache, instrument, name) for name in ("train", "validation"))
    x_train = torch.from_numpy(stored[train_rows].copy()).to(device)
    x_val = torch.from_numpy(stored[val_rows].copy()).float().to(device)
    y_train, y_val = labels[train_rows].to(device), labels[val_rows].to(device)
    codec_path = Path(codec) if codec else cache / "codec_base.pth"
    decoder = load_drum_codec(codec_path, device)
    reference = load_reference(cache, instrument)
    # Row order matters: a likeness score needs to know which values occur together.
    reference_rows = json.loads((cache / instrument / "reference.json").read_text())
    architecture = {"channels": x_train.shape[1], "frames": x_train.shape[2], "width": width,
                    "layers": layers, "heads": heads, "dropout": dropout}
    model = LatentDenoiser(instrument, **architecture)
    model.set_labels(y_train.cpu())
    model.set_latents(x_train.cpu())
    model = model.to(device)
    x_val = model.normalize(x_val)
    average = Average(model, 0.9995)
    average.model.label_bank = model.label_bank
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.99), weight_decay=0.01)
    on_gpu = torch.device(device).type == "cuda"
    forward = torch.compile(model) if on_gpu else model
    config = {
        "instrument": instrument, "backend": "latent", "device": str(device), "epochs": math.ceil(steps / interval),
        "max_steps": steps, "steps_per_epoch": interval, "batch_size": batch_size, "learning_rate": learning_rate,
        "optimizer": "AdamW", "seed": seed, "corpus_samples": len(labels), "train_samples": len(x_train),
        "val_samples": len(x_val), "parameters": sum(p.numel() for p in model.parameters()),
        "architecture": architecture, "slider_dropout": slider_dropout, "free_dropout": free_dropout,
        "eval_guidance": guidance, "eval_steps": eval_steps, "eval_hits": eval_hits, "descriptors": profile.descriptor_keys,
        "objective": "flow matching on drum-codec latents", "preprocessing": PREPROCESSING,
        "validation_objective": "flow matching, fixed noise and levels, held-out hits",
        "checkpoint": str(out / "best.pth"), "max_minutes": max_minutes, **common_config(cache, [instrument], device)}
    run = TrainingRun(runs_root(runs_dir), config, name=run_name, notes={
        "objective": intent, "hypothesis": hypothesis, "success_criteria": success_criteria})
    out.mkdir(parents=True)
    generator = torch.Generator(device=device).manual_seed(seed + 1)
    amp = dict(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=on_gpu)

    def flow_loss(network, x, y, t, noise, keep=None):
        mixed = (1 - t)[:, None, None] * x + t[:, None, None] * noise
        with torch.autocast(**amp):
            predicted = network(mixed, t, y, keep)
        return (predicted.float() - (noise - x)).square().mean((1, 2))

    fixed = torch.Generator().manual_seed(seed + 2)
    val_noise = torch.randn(x_val.shape, generator=fixed).to(device)
    val_t = ((torch.arange(len(x_val)) + 0.5) / len(x_val))[torch.randperm(len(x_val), generator=fixed)].to(device)
    chosen = torch.randperm(len(x_val), generator=fixed)[:eval_hits]

    @torch.no_grad()
    def validate(network):
        values = torch.cat([flow_loss(network, x_val[i:i + 256], y_val[i:i + 256], val_t[i:i + 256], val_noise[i:i + 256])
                            for i in range(0, len(x_val), 256)])
        return {"val_loss": float(values.mean()), "val_loss_low_noise": float(values[val_t < 1 / 3].mean()),
                "val_loss_high_noise": float(values[val_t > 2 / 3].mean())}

    def listen(step):
        targets = y_val[chosen]
        with torch.autocast(**amp):
            z = average.model.sample(targets, seed=1000, steps=eval_steps, guidance=guidance)
        audio = render_latents(decoder, z.float())
        result, measured = judge(audio, targets, average.model, reference, profile)
        clips = [{"name": f"hit{i}", "label": f"Hit {i + 1}", "role": "model", "audio": audio[i, 0].numpy(),
                  "targets": dict(zip(profile.descriptor_keys, targets[i].tolist())),
                  "measured": dict(zip(profile.descriptor_keys, measured[i].tolist()))} for i in range(min(6, len(audio)))]
        write_samples(run, step, clips)
        return result

    def save(name, step, extra):
        save_checkpoint(out / name, {
            "model_kind": CHECKPOINT_KIND, "kind": "latent", "instrument": instrument,
            "descriptors": profile.descriptor_keys, "sample_rate": SAMPLE_RATE, "length": AUDIO_LENGTH,
            "architecture": architecture, "model": average.model.state_dict(), "label_bank": model.label_bank,
            "epoch": math.ceil(step / interval), "steps_trained": step, "guidance": guidance,
            "codec": {"path": codec_path.name, "latent_space": latent_space_id(decoder)},
            "reference": {k: torch.tensor(v, dtype=torch.float32) for k, v in reference_rows["metrics"].items()},
            "reference_files": reference_rows["n_files"],
            "preprocessing": PREPROCESSING, "experimental": True,
            "listening_judged": False, "manifest_sha256": None,
            "training": {"run_id": run.id, "seed": seed, "learning_rate": learning_rate, "batch_size": batch_size,
                         "max_steps": steps, "slider_dropout": slider_dropout, "free_dropout": free_dropout}, **extra})

    started, step, best = time.monotonic(), 0, float("inf")
    try:
        run.epoch({"epoch": 0, "steps": 0, "train_loss": None, **validate(average.model)})
        while step < steps:
            began, total, count = time.monotonic(), 0.0, 0
            model.train()
            while step < steps and count < interval:
                rate = _lr(step, steps, learning_rate, 500)
                for group in optimizer.param_groups:
                    group["lr"] = rate
                rows = torch.randint(len(x_train), (batch_size,), generator=generator, device=device)
                x, y = model.normalize(x_train[rows].float()), y_train[rows]
                noise = torch.randn(x.shape, generator=generator, device=device)
                # Logit-normal levels spend the effort in the middle of the walk.
                t = torch.sigmoid(torch.randn(batch_size, generator=generator, device=device))
                keep = torch.rand(y.shape, generator=generator, device=device) >= slider_dropout
                keep &= (torch.rand(batch_size, 1, generator=generator, device=device) >= free_dropout)
                loss = flow_loss(forward, x, y, t, noise, keep).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                average.update(model)
                total = total + loss.detach()
                step += 1
                count += 1
                if step % 50 == 0:
                    if not torch.isfinite(total):
                        raise FloatingPointError("training loss became non-finite")
                    run.progress(phase="training", epoch=math.ceil(step / interval), batch=count, batches=interval, steps=step)
                    if (time.monotonic() - started) / 60 > max_minutes:
                        break
            row = {"epoch": math.ceil(step / interval), "steps": step, "train_loss": float(total) / count,
                   **validate(average.model), "learning_rate": rate}
            last = step >= steps or (time.monotonic() - started) / 60 > max_minutes
            if row["epoch"] % listen_every == 0 or last:
                run.progress(phase="rendering samples", force=True)
                row.update(listen(step))
            row["epoch_seconds"] = time.monotonic() - began
            run.epoch(row)
            print(json.dumps(row), flush=True)
            if row["val_loss"] < best:
                best = row["val_loss"]
                save("best.pth", step, {"validation_loss": best})
            if "frechet" in row:
                save("last.pth", step, {"validation_loss": row["val_loss"], "evaluation": {
                    k: row[k] for k in ("control_correlation", "control_quantile_error", "corpus_score", "frechet")}})
            if last:
                break
        run.finish()
    except BaseException as error:
        run.finish("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", f"{type(error).__name__}: {error}")
        raise
    return {"checkpoint": str(out / "best.pth"), "run_id": run.id, "steps": step, "best_validation_loss": best}
