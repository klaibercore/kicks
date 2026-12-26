"""Command-line entry point.

Every command takes ``--instrument`` and derives its paths from that
instrument's profile, so `kicks train -i snare` reads ``data/snares`` and writes
``models/snare/`` without any further arguments. Explicit paths still win when
given. Implementations are imported lazily — `kicks eval` should not wait on
torch and BigVGAN to load.
"""

from __future__ import annotations

import typer

app = typer.Typer(
    name="kicks",
    help="Local drum synthesis and analysis (DSP, VAE and waveform diffusion).",
    no_args_is_help=True,
)

INSTRUMENT = typer.Option(
    None, "--instrument", "-i",
    help="Drum type: kick, snare or hihat. Defaults to KICKS_INSTRUMENT, then kick.",
)


@app.command()
def instruments() -> None:
    """List the registered instruments and whether each has a trained model."""
    import os

    from rich.console import Console
    from rich.table import Table

    from kicks.instruments import DEFAULT_INSTRUMENT, available, get_profile

    table = Table(title="Instruments")
    for col in ("Name", "Sliders", "Corpus", "Checkpoint", "Trained"):
        table.add_column(col)
    for name in available():
        p = get_profile(name)
        trained = os.path.exists(p.paths.checkpoint)
        label = f"{p.name}{'  (default)' if name == DEFAULT_INSTRUMENT else ''}"
        table.add_row(
            label,
            ", ".join(p.descriptor_labels),
            p.paths.data_dir,
            p.paths.checkpoint,
            "[green]yes[/green]" if trained else "[yellow]no[/yellow]",
        )
    Console().print(table)


@app.command()
def train(
    instrument: str = INSTRUMENT,
    data: str = typer.Option(None, "--data", "-d", help="Corpus directory"),
    epochs: int = typer.Option(200, "--epochs", "-e", help="Number of training epochs"),
    latent_dim: int = typer.Option(None, "--latent-dim", help="VAE latent dimension"),
    beta: float = typer.Option(0.02, "--beta", help="KL beta weight (capped in cyclical annealing)"),
    free_bits: float = typer.Option(0.2, "--free-bits", help="Per-dim KL floor in nats (prevents posterior collapse)"),
    beta_cycles: int = typer.Option(4, "--beta-cycles", help="Number of cyclical beta annealing cycles"),
    batch_size: int = typer.Option(32, "--batch-size", "-b", help="Batch size"),
    transient_weight: float = typer.Option(None, "--transient-weight", help="Override the profile's transient-fidelity loss weight (0 = off)"),
    hf_detail_weight: float = typer.Option(0.0, "--hf-detail-weight", min=0.0, help="Symmetric reference-weighted HF detail loss (stage-2 experiment; 0 = off)"),
    attack_change_weight: float = typer.Option(0.0, "--attack-change-weight", min=0.0, help="Frame-to-frame attack change matching loss (stage-2 experiment; 0 = off)"),
    residual: bool = typer.Option(False, "--residual", help="Residual block after every conv stage (stage-3 experiment; new models only)"),
    latent_skips: bool = typer.Option(False, "--latent-skips", help="Inject the latent at every decoder scale (stage-3 experiment; new models only)"),
    soft_logvar: bool = typer.Option(False, "--soft-logvar", help="Bound logvar with 10·tanh(x/10) instead of a hard clamp, so the KL keeps a gradient at the rail (new models only)"),
    beta_floor: float = typer.Option(0.0, "--beta-floor", min=0.0, max=1.0, help="Minimum beta during annealing, as a fraction of --beta (0 = ramps from zero)"),
    beta_anneal_epochs: int = typer.Option(None, "--beta-anneal-epochs", min=1, help="Epochs the beta cycles span (default: --epochs). Set to the full run length when screening a recipe with fewer epochs"),
    preview: int = typer.Option(10, "--preview", help="Reconstructions and samples to render after training (0 = skip)"),
    resume: str = typer.Option(None, "--resume", help="Fine-tune this checkpoint with a fresh optimizer"),
    learning_rate: float = typer.Option(None, "--learning-rate", help="Defaults to 1e-4 for fine-tuning, 1e-3 for a new model"),
    model_dir: str = typer.Option(None, "--model-dir", help="Root for this run's VAE weights (candidate models); shared vocoder weights stay in the default root"),
    seed: int = typer.Option(42, "--seed", help="Reproducible training and validation split"),
    run_name: str = typer.Option(None, "--run-name", help="Name shown in the training dashboard"),
    intent: str = typer.Option("", "--intent", help="Audible problem this experiment should solve"),
    hypothesis: str = typer.Option("", "--hypothesis", help="What changed and why it should help"),
    success_criteria: str = typer.Option("", "--success-criteria", help="Metrics and listening checks required for success"),
    runs_dir: str = typer.Option(None, "--runs-dir", help="Training records root (default: output/training or KICKS_RUNS_DIR)"),
) -> None:
    """Train the VAE for one instrument."""
    import os

    import soundfile as sf
    import torch
    from torch import optim
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.utils.data import DataLoader

    from kicks.audio.constants import SAMPLE_RATE
    from kicks.audio.vocoder import load_vocoder, resolve_vocoder_type, spec_to_audio
    from kicks.config import get_device, load_vae_from_checkpoint
    from kicks.data import DrumDataset
    from kicks.instruments import get_profile
    from kicks.nn import VAE
    from kicks.training import train as train_loop

    if model_dir:
        # Candidate VAE weights get their own root. The shared vocoder weights
        # (DisCoder's 1.7 GB download, the tuned BigVGAN) stay in the default
        # root, or a run into a fresh --model-dir re-downloads DisCoder.
        shared_root = os.environ.get("KICKS_MODEL_DIR", "models")
        os.environ.setdefault("KICKS_DISCODER_DIR", os.path.join(shared_root, "discoder"))
        os.environ.setdefault("KICKS_VOCODER_DIR", os.path.join(shared_root, "vocoder"))
        os.environ["KICKS_MODEL_DIR"] = model_dir
    if epochs < 1 or batch_size < 1:
        raise typer.BadParameter("epochs and batch size must be positive")
    torch.manual_seed(seed)
    profile = get_profile(instrument)
    data = data or profile.paths.data_dir
    latent_dim = latent_dim or profile.latent_dim
    os.makedirs(profile.paths.model_dir or ".", exist_ok=True)
    os.makedirs(profile.paths.output_dir or ".", exist_ok=True)

    if resume and (residual or latent_skips or soft_logvar):
        raise typer.BadParameter("--residual/--latent-skips/--soft-logvar describe a new model; a resumed checkpoint keeps its own architecture")

    device = get_device()
    model = (load_vae_from_checkpoint(resume, device)[0] if resume
             else VAE(latent_dim=latent_dim, residual=residual, latent_skips=latent_skips,
                      soft_logvar=soft_logvar).to(device))
    dataset = DrumDataset(data, profile, n_frames=model.n_frames)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    lr = learning_rate if learning_rate is not None else (1e-4 if resume else 1e-3)
    if lr <= 0:
        raise typer.BadParameter("learning rate must be positive")
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters, latent_dim={model.latent_dim}, device={device}, "
          f"residual={model.residual}, latent_skips={model.latent_skips}, soft_logvar={model.soft_logvar}")

    train_loop(
        model, dataloader, optimizer, profile,
        epochs=epochs, device=device,
        beta=beta, free_bits=free_bits,
        beta_anneal_epochs=0 if resume else (beta_anneal_epochs or epochs), beta_cycles=beta_cycles,
        scheduler=scheduler, transient_weight=transient_weight,
        seed=seed, source_checkpoint=resume,
        hf_detail_weight=hf_detail_weight, attack_change_weight=attack_change_weight,
        beta_floor=beta_floor,
        run_name=run_name, intent=intent, hypothesis=hypothesis,
        success_criteria=success_criteria, runs_dir=runs_dir,
    )

    if preview > 0:
        import numpy as np
        from kicks.synthesis.generator import fit_latent_prior

        out_dir = profile.paths.output_dir
        vocoder = load_vocoder(device, resolve_vocoder_type(profile), profile.paths.vocoder_dir)
        model, _ = load_vae_from_checkpoint(profile.paths.checkpoint, device)
        prior = fit_latent_prior(model, device, data, profile.paths.latent_prior)
        prior.random_state = np.random.RandomState(seed)
        preview_latents, _ = prior.sample(preview)
        with torch.no_grad():
            for i in range(min(preview * 2, len(dataset))):
                mu, _ = model.encode(dataset[i].unsqueeze(0).to(device))
                recon = model.decode(mu)
                audio = spec_to_audio(recon, vocoder, device)
                path = os.path.join(out_dir, f"recon_{i + 1}.wav")
                sf.write(path, audio.squeeze(0).numpy(), SAMPLE_RATE, subtype="PCM_24")
            for i in range(preview):
                spec = model.decode(torch.tensor(preview_latents[i:i+1], dtype=torch.float32, device=device))
                audio = spec_to_audio(spec, vocoder, device)
                path = os.path.join(out_dir, f"gen_{i + 1}.wav")
                sf.write(path, audio.squeeze(0).numpy(), SAMPLE_RATE, subtype="PCM_24")
        print(f"Wrote reconstructions and samples to {out_dir}/")

    print("Done!")


@app.command("diffusion-train")
def diffusion_train(
    instrument: str = INSTRUMENT,
    data: str = typer.Option(None, "--data", "-d", help="Corpus directory"),
    epochs: int = typer.Option(200, "--epochs", "-e", help="Number of training epochs"),
    batch_size: int = typer.Option(8, "--batch-size", "-b", help="Micro-batch size; waveform activations are far larger than spectrogram ones"),
    grad_accum: int = typer.Option(4, "--grad-accum", help="Micro-batches per optimizer step (effective batch = batch size x this)"),
    learning_rate: float = typer.Option(None, "--learning-rate", help="Defaults to 3e-5 for fine-tuning, 1e-4 for a new model"),
    amp: bool = typer.Option(False, "--amp", help="Run the network in bfloat16; for CUDA only, slower on Apple Silicon"),
    cond_dropout: float = typer.Option(0.1, "--cond-dropout", min=0.0, max=0.99, help="Fraction of samples trained unconditioned; enables guidance at sampling (0 = off)"),
    ema_decay: float = typer.Option(0.999, "--ema-decay", min=0.0, max=0.9999, help="EMA decay for the weights that are validated and saved"),
    channels: str = typer.Option(None, "--channels", help="Comma-separated feature widths per scale"),
    factors: str = typer.Option(None, "--factors", help="Comma-separated length reduction per scale (1 or even)"),
    cond_dim: int = typer.Option(128, "--cond-dim", min=8, help="Width of the noise/descriptor conditioning embedding"),
    blocks: int = typer.Option(2, "--blocks", min=1, help="Residual blocks per encoder and decoder stage"),
    attention_scales: int = typer.Option(3, "--attention-scales", min=0, help="Deepest scales that get self-attention"),
    attention_heads: int = typer.Option(4, "--attention-heads", min=1, help="Attention heads per attention block"),
    val_split: float = typer.Option(0.1, "--val-split", min=0.01, max=0.9, help="Validation fraction of the corpus"),
    eval_every: int = typer.Option(0, "--eval-every", min=0, help="Epochs between descriptor-target proxies; each one costs a full sampling pass (0 = off)"),
    eval_steps: int = typer.Option(20, "--eval-steps", min=1, help="Sampler steps used by the descriptor-target proxy"),
    eval_samples: int = typer.Option(8, "--eval-samples", min=1, help="Validation hits resampled for the descriptor-target proxy"),
    eval_guidance: float = typer.Option(1.0, "--eval-guidance", help="Guidance scale used by the descriptor-target proxy"),
    preview: int = typer.Option(0, "--preview", min=0, help="Hits to sample after training; each one costs a full sampling pass"),
    preview_steps: int = typer.Option(50, "--preview-steps", min=1, help="Sampler steps for the post-training previews"),
    resume: str = typer.Option(None, "--resume", help="Fine-tune this diffusion checkpoint with a fresh optimizer"),
    model_dir: str = typer.Option(None, "--model-dir", help="Root for this run's candidate weights"),
    seed: int = typer.Option(42, "--seed", help="Reproducible initialization, split and noise draws"),
    run_name: str = typer.Option(None, "--run-name", help="Name shown in the training dashboard"),
    intent: str = typer.Option("", "--intent", help="Audible problem this experiment should solve"),
    hypothesis: str = typer.Option("", "--hypothesis", help="What changed and why it should help"),
    success_criteria: str = typer.Option("", "--success-criteria", help="Metrics and listening checks required for success"),
    runs_dir: str = typer.Option(None, "--runs-dir", help="Training records root (default: output/training or KICKS_RUNS_DIR)"),
) -> None:
    """Train the descriptor-conditioned waveform diffusion backend (issue #3)."""
    import os

    import torch
    from torch import optim
    from torch.optim.lr_scheduler import CosineAnnealingLR

    from kicks.config import get_device, load_diffusion_from_checkpoint
    from kicks.data import WaveformDataset
    from kicks.instruments import get_profile
    from kicks.nn import WaveformUNet
    from kicks.nn.diffusion import DEFAULT_CHANNELS, DEFAULT_FACTORS
    from kicks.synthesis.diffusion import draw_labels, sample_hits
    from kicks.training import train_diffusion

    def widths(text, fallback):
        if not text:
            return fallback
        try:
            values = tuple(int(part) for part in text.replace(" ", "").split(","))
        except ValueError:
            raise typer.BadParameter(f"expected comma-separated integers, got {text!r}") from None
        if not values or any(v < 1 for v in values):
            raise typer.BadParameter("every entry must be a positive integer")
        return values

    if model_dir:
        # This backend has no vocoder in its path, so only the weight root moves.
        os.environ["KICKS_MODEL_DIR"] = model_dir
    torch.manual_seed(seed)
    profile = get_profile(instrument)
    data = data or profile.paths.data_dir
    os.makedirs(profile.paths.model_dir or ".", exist_ok=True)
    os.makedirs(profile.paths.output_dir or ".", exist_ok=True)

    architecture_flags = (channels, factors, cond_dim != 128, blocks != 2,
                          attention_scales != 3, attention_heads != 4)
    if resume and any(architecture_flags):
        raise typer.BadParameter(
            "architecture options describe a new model; a resumed checkpoint keeps its own",
        )

    device = get_device()
    if resume:
        model, _ = load_diffusion_from_checkpoint(resume, device, profile)
    else:
        model = WaveformUNet(
            n_descriptors=len(profile.descriptors),
            channels=widths(channels, DEFAULT_CHANNELS),
            factors=widths(factors, DEFAULT_FACTORS),
            cond_dim=cond_dim, blocks_per_scale=blocks,
            attention_scales=attention_scales, attention_heads=attention_heads,
        ).to(device)

    dataset = WaveformDataset(data, profile, length=model.length)
    lr = learning_rate if learning_rate is not None else (3e-5 if resume else 1e-4)
    if lr <= 0:
        raise typer.BadParameter("learning rate must be positive")
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"Denoiser: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{model.length} samples, {model.n_descriptors} descriptors, device={device}, "
          f"channels={list(model.channels)}, factors={list(model.factors)}")

    train_diffusion(
        model, dataset, optimizer, profile,
        epochs=epochs, device=device, batch_size=batch_size, val_split=val_split,
        seed=seed, scheduler=scheduler, cond_dropout=cond_dropout,
        ema_decay=ema_decay, grad_accum=grad_accum, amp=amp,
        eval_every=eval_every, eval_steps=eval_steps, eval_samples=eval_samples,
        eval_guidance=eval_guidance, source_checkpoint=resume,
        run_name=run_name, intent=intent, hypothesis=hypothesis,
        success_criteria=success_criteria, runs_dir=runs_dir,
    )

    if preview > 0:
        import soundfile as sf

        from kicks.audio.constants import SAMPLE_RATE

        best, _ = load_diffusion_from_checkpoint(
            profile.paths.diffusion_checkpoint, device, profile,
        )
        labels = draw_labels(best, preview, None, profile, seed)
        waves = sample_hits(best, labels, steps=preview_steps, seed=seed, device=device)
        for i, audio in enumerate(waves, 1):
            path = os.path.join(profile.paths.output_dir, f"diff_{i}.wav")
            sf.write(path, audio.numpy(), SAMPLE_RATE, subtype="PCM_24")
        print(f"Wrote {preview} previews to {os.path.normpath(profile.paths.output_dir)}/")

    print("Done!")


@app.command("diffusion-generate")
def diffusion_generate(
    instrument: str = INSTRUMENT,
    count: int = typer.Option(10, "--count", "-n", help="Number of samples to generate"),
    checkpoint: str = typer.Option(None, "--checkpoint", help="Denoiser weights (default: the profile's diffusion_best.pth)"),
    out: str = typer.Option(None, "--out", "-o", help="Output directory"),
    steps: int = typer.Option(50, "--steps", min=1, help="Sampler steps; fewer is faster and coarser"),
    guidance: float = typer.Option(1.0, "--guidance", help="Classifier-free guidance scale (1 = plain conditional)"),
    seed: int = typer.Option(-1, "--seed", help="Texture seed: the starting noise (-1 = random)"),
    label_seed: int = typer.Option(-1, "--label-seed", help="Seed for descriptor targets that were not given (-1 = random)"),
    target: list[str] = typer.Option(None, "--target", "-t", metavar="KEY=VALUE", help="Pin one descriptor, in the profile's own units; repeatable"),
    unconditional: bool = typer.Option(False, "--unconditional", help="Sample from the null embedding instead of descriptor targets"),
    prefix: str = typer.Option("diff", "--prefix", help="Filename prefix for the written samples"),
) -> None:
    """Sample one-shots from the waveform diffusion backend (no VAE, no vocoder)."""
    import random

    from kicks.synthesis.diffusion import generate_diffusion

    targets: dict[str, float] = {}
    for item in target or []:
        key, separator, value = item.partition("=")
        if not separator:
            raise typer.BadParameter(f"expected KEY=VALUE, got {item!r}")
        try:
            targets[key.strip()] = float(value)
        except ValueError:
            raise typer.BadParameter(f"{value!r} is not a number") from None

    try:
        generate_diffusion(
            count=count, instrument=instrument, checkpoint=checkpoint, out_dir=out,
            steps=steps, guidance=guidance,
            seed=random.randrange(2 ** 31) if seed < 0 else seed,
            label_seed=random.randrange(2 ** 31) if label_seed < 0 else label_seed,
            targets=targets or None, unconditional=unconditional, prefix=prefix,
        )
    except (ValueError, FileNotFoundError) as error:
        raise typer.BadParameter(str(error)) from None


@app.command()
def dashboard(
    port: int = typer.Option(6060, "--port", "-p", min=1, max=65535, help="Local dashboard port"),
    runs_dir: str = typer.Option(None, "--runs-dir", help="Training records root (default: output/training or KICKS_RUNS_DIR)"),
    modal: bool = typer.Option(False, "--modal", help="Also mirror every launched Modal job into the dashboard while it runs"),
) -> None:
    """View live training KPIs, compare runs and edit experiment notes."""
    import subprocess
    from pathlib import Path

    from kicks.training.tracking import dashboard_server, runs_root

    root = runs_root(runs_dir)
    mirror = None
    if modal:
        script = Path(__file__).resolve().parents[1] / "scripts/modal_train.py"
        if root.resolve() != script.parents[1] / "output/training":
            raise typer.BadParameter("the Modal mirror writes to output/training; omit --runs-dir", param_hint="--modal")
        # Read-only: copies run records and samples, never starts or stops a job.
        mirror = subprocess.Popen(["uv", "run", "--script", str(script), "live", "--all", "--confirm-cloud", "--interval", "15"])
    server = dashboard_server(root, port)
    print(f"Training dashboard: http://127.0.0.1:{port}", flush=True)
    print(f"Reading runs from {root.resolve()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if mirror is not None:
            mirror.terminate()


@app.command()
def fidelity(
    instrument: str = INSTRUMENT,
    checkpoint: str = typer.Option(None, "--checkpoint", "-c", help="VAE weights to audit (default: the instrument's served checkpoint)"),
    data: str = typer.Option(None, "--data", "-d", help="Corpus directory (default: the instrument's)"),
    out: str = typer.Option(None, "--out", "-o", help="Report directory (default: output/<instrument>/fidelity/<timestamp>)"),
    count: int = typer.Option(16, "--count", "-n", min=1, help="Corpus hits to reconstruct and pair for listening"),
    generate: int = typer.Option(8, "--generate", min=0, help="Fresh generations from the latent prior (0 = skip)"),
    vocoder: str = typer.Option(None, "--vocoder", help="discoder | bigvgan | griffinlim (default: the profile's own)"),
    run: str = typer.Option(None, "--run", help="Training run ID (or unique prefix) to attach the report to; also selects its held-out split"),
    runs_dir: str = typer.Option(None, "--runs-dir", help="Training records root (default: output/training or KICKS_RUNS_DIR)"),
    seed: int = typer.Option(20260916, "--seed", help="Sample selection and pair-order seed"),
    note: str = typer.Option("", "--note", help="Short note stored with the attached report"),
    split_seed: int = typer.Option(None, "--split-seed", help="Without --run: measure on the validation split this training seed produced (corpus must be unchanged since)"),
    val_split: float = typer.Option(0.1, "--val-split", help="Validation ratio that split used"),
) -> None:
    """Measure rendered audio against matched references; write blind A/B pairs."""
    from kicks.analysis.fidelity import run_fidelity

    run_fidelity(instrument=instrument, checkpoint=checkpoint, data=data, out_dir=out, count=count,
                 generate=generate, vocoder=vocoder, run_id=run, runs_dir=runs_dir, seed=seed, note=note,
                 split_seed=split_seed, val_split=val_split)


@app.command()
def promote(
    instrument: str = INSTRUMENT,
    checkpoint: str = typer.Option(..., "--checkpoint", "-c", help="Candidate weights to adopt as the served model"),
    run: str = typer.Option(..., "--run", help="Training run ID (or unique prefix) the decision belongs to"),
    decision: str = typer.Option("", "--decision", help="Written decision (default: the run's notebook decision)"),
    runs_dir: str = typer.Option(None, "--runs-dir", help="Training records root (default: output/training or KICKS_RUNS_DIR)"),
    allow_missing_evidence: bool = typer.Option(False, "--allow-missing-evidence", help="Promote without an attached fidelity and controls report"),
) -> None:
    """Adopt a candidate checkpoint, recording decision, evidence and checkpoint identity."""
    import json

    from kicks.instruments import get_profile
    from kicks.training.promotion import PromotionRefused, promote as promote_checkpoint

    try:
        summary = promote_checkpoint(get_profile(instrument), checkpoint, run, decision=decision,
                                     runs_dir=runs_dir, allow_missing_evidence=allow_missing_evidence)
    except (PromotionRefused, FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    print(json.dumps(summary, indent=2))
    print("Restart `kicks serve` to pick up the new weights; the slider calibration refits on first use.")


@app.command()
def serve(
    instrument: str = INSTRUMENT,
    port: int = typer.Option(8080, "--port", "-p", help="API port"),
    host: str = typer.Option("127.0.0.1", "--host", help="API host (loopback by default)"),
    backend: str = typer.Option("auto", "--backend", help="Startup engine: auto, dsp, vae or diffusion; auto uses DSP when no model is available"),
    data: str = typer.Option(None, "--data", "-d", help="Override the corpus root directory"),
    griffin_lim: bool = typer.Option(False, "--griffin-lim", help="Use classical reconstruction (lower quality, no model download)"),
    vocoder: str = typer.Option(None, "--vocoder", help="Force one backend for every instrument: discoder, bigvgan or griffinlim (default: each profile's own)"),
    control: str = typer.Option(None, "--control", help="Slider basis: 'descriptor' (default) or 'pca'"),
    diffusion: list[str] = typer.Option(
        None, "--diffusion",
        help="Also serve a waveform diffusion checkpoint, as INSTRUMENT=PATH (repeatable); "
             "requests select it with backend=diffusion",
    ),
    neural: list[str] = typer.Option(None,"--neural",help="Serve a candidate as INSTRUMENT:KIND=PATH (repeatable); inspect kinds with neural-models"),
    neural_root: str = typer.Option(None,"--neural-root",help="Serve best.pth from INSTRUMENT-KIND subdirectories of a local candidate root"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes (development)"),
) -> None:
    """Start the REST API (the website in web/ is its client)."""
    import os

    import uvicorn

    from kicks.instruments import get_profile

    profile = get_profile(instrument)
    from kicks.nn.research import KINDS
    if backend not in ("auto", "dsp", "vae", "diffusion", *KINDS):
        raise typer.BadParameter("unknown backend; inspect neural-models")
    os.environ["KICKS_BACKEND"] = backend
    os.environ["KICKS_INSTRUMENT"] = profile.name
    control = control or os.environ.get("KICKS_CONTROL", "descriptor")
    if control not in ("pca", "descriptor"):
        raise typer.BadParameter("control must be 'descriptor' or 'pca'")
    os.environ["KICKS_CONTROL"] = control
    if data:
        os.environ["KICKS_DATA_DIR"] = data
    backend = "griffinlim" if griffin_lim else vocoder or os.environ.get("KICKS_VOCODER")
    if backend:
        if backend not in ("discoder", "bigvgan", "griffinlim"):
            raise typer.BadParameter("vocoder must be 'discoder', 'bigvgan', or 'griffinlim'")
        os.environ["KICKS_VOCODER"] = backend

    if diffusion:
        from kicks.api.state import parse_diffusion_checkpoints

        spec = ",".join(diffusion)
        try:
            served = parse_diffusion_checkpoints(spec)
        except (ValueError, KeyError) as exc:
            raise typer.BadParameter(str(exc), param_hint="--diffusion") from exc
        missing = [path for path in served.values() if not os.path.exists(path)]
        if missing:
            raise typer.BadParameter(f"not found: {', '.join(missing)}", param_hint="--diffusion")
        os.environ["KICKS_DIFFUSION"] = spec
        for name, path in served.items():
            print(f"Diffusion backend for {name}: {path} (experimental; not a promoted model)")

    if neural_root:
        from pathlib import Path
        from kicks.instruments import available
        root=Path(neural_root)
        discovered=[f'{name}:{kind}={root/f"{name}-{kind}"/"best.pth"}'
                    for name in available() for kind in KINDS if (root/f'{name}-{kind}'/'best.pth').is_file()]
        if not discovered: raise typer.BadParameter('no candidate checkpoints found',param_hint='--neural-root')
        neural=[*(neural or []),*discovered]
    if neural:
        from kicks.api.state import parse_research_checkpoints
        spec=','.join(neural)
        try:
            served=parse_research_checkpoints(spec)
            for path in served.values():
                if not os.path.isfile(path): raise ValueError(f'not found: {path}')
        except (ValueError,KeyError) as exc:
            raise typer.BadParameter(str(exc),param_hint='--neural') from exc
        os.environ['KICKS_RESEARCH']=spec

    print(f"Serving {profile.display_name} on http://{host}:{port}")
    uvicorn.run("kicks.api:app", host=host, port=port, reload=reload)


@app.command()
def generate(
    instrument: str = INSTRUMENT,
    count: int = typer.Option(10, "--count", "-n", help="Number of samples to generate"),
    best_of: int = typer.Option(4, "--best-of", "-k", help="Candidates decoded per output slot; best eval score wins"),
    data: str = typer.Option(None, "--data", "-d", help="Corpus directory (latent prior + eval reference)"),
    out: str = typer.Option(None, "--out", "-o", help="Output directory"),
    seed: int = typer.Option(-1, "--seed", help="Random seed (-1 = random)"),
    griffin_lim: bool = typer.Option(False, "--griffin-lim", help="Use classical reconstruction without a model download"),
    vocoder: str = typer.Option(None, "--vocoder", envvar="KICKS_VOCODER", help="discoder, bigvgan or griffinlim (default: the profile's own)"),
    refresh_prior: bool = typer.Option(False, "--refresh-prior", help="Re-fit the cached latent GMM prior"),
) -> None:
    """Generate one-shots by sampling the corpus latent prior (best-of-k selection)."""
    from kicks.synthesis import generate as generate_samples

    generate_samples(
        count=count,
        best_of=best_of,
        instrument=instrument,
        data_dir=data,
        out_dir=out,
        seed=None if seed < 0 else seed,
        vocoder_type="griffinlim" if griffin_lim else vocoder,
        refresh_prior=refresh_prior,
    )


@app.command("eval")
def evaluate(
    instrument: str = INSTRUMENT,
    generated: str = typer.Option("output", "--generated", "-g", help="Directory with generated .wav files"),
    pattern: str = typer.Option("gen_*.wav", "--pattern", help="Glob pattern for generated files"),
    reference: str = typer.Option(None, "--reference", "-r", help="Reference corpus directory"),
    ref_samples: int = typer.Option(400, "--ref-samples", help="Corpus subsample size for reference stats"),
    refresh_ref: bool = typer.Option(False, "--refresh-ref", help="Recompute cached reference statistics"),
    json_out: str = typer.Option("", "--json", help="Write full results to this JSON path"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Only print scores, not per-metric verdicts"),
) -> None:
    """Score generated samples against the corpus and explain how they sound."""
    from kicks.analysis.evaluation import run_eval

    run_eval(
        generated=generated,
        reference=reference,
        instrument=instrument,
        pattern=pattern,
        ref_samples=ref_samples,
        refresh_ref=refresh_ref,
        json_out=json_out or None,
        verbose=not quiet,
    )


@app.command()
def cluster(
    instrument: str = INSTRUMENT,
    data: str = typer.Option(None, "--data", "-d", help="Corpus directory"),
    samples: int = typer.Option(0, "--samples", "-n", help="Number of samples to cluster (0 = all)"),
) -> None:
    """Run GMM clustering and descriptor PCA over the corpus."""
    from kicks.analysis.clustering import run_cluster

    run_cluster(
        data=data, instrument=instrument,
        n_samples=samples if samples > 0 else None,
    )


@app.command("publish-analysis")
def publish_analysis(
    instrument: str = INSTRUMENT,
    out: str = typer.Option("web/public/analysis", "--out", "-o", help="Directory the website serves analysis data from"),
    all_instruments: bool = typer.Option(True, "--all/--only", help="Publish every analysed instrument (default) or only --instrument"),
) -> None:
    """Export cluster reports and cluster audio as static data for the website."""
    from kicks.analysis.publish import publish_analysis as publish

    names = None if all_instruments and instrument is None else [instrument]
    published = publish(out_dir=out, instruments=names)
    print(f"Published {len(published)} instrument(s) to {out}/")


@app.command()
def strip(
    instrument: str = INSTRUMENT,
    data: str = typer.Option(None, "--data", "-d", help="Sample directory"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Analyze without modifying files"),
    backup: bool = typer.Option(True, "--backup/--no-backup", help="Copy originals to a backup dir before modifying"),
    exclude_loops: bool = typer.Option(True, "--exclude-loops/--keep-loops", help="Detect and exclude full loops"),
    move_loops: bool = typer.Option(False, "--move-loops", help="Move detected loops out of the source dir (default: copy only)"),
) -> None:
    """Isolate single hits, trimming loop bleed and other instruments."""
    from kicks.corpus import run_strip

    run_strip(
        data=data,
        instrument=instrument,
        dry_run=dry_run,
        backup=backup,
        exclude_loops=exclude_loops,
        move_loops=move_loops,
    )


@app.command()
def clean(
    instrument: str = INSTRUMENT,
    data: str = typer.Option(None, "--data", "-d", help="Corpus directory to clean"),
    quarantine: str = typer.Option(None, "--quarantine", help="Where quarantined files are moved"),
    outlier_pct: float = typer.Option(2.0, "--outlier-pct", help="Percent of most atypical samples to quarantine"),
    apply: bool = typer.Option(False, "--apply", help="Actually move files (default: dry run)"),
) -> None:
    """Quarantine loops, double-hits and perceptual outliers from the corpus."""
    from kicks.corpus import run_clean

    run_clean(
        data=data, instrument=instrument, quarantine_dir=quarantine,
        outlier_pct=outlier_pct, apply=apply,
    )


@app.command()
def listen(
    instrument: str = INSTRUMENT,
    corpus: bool = typer.Option(False, "--corpus", help="Play corpus source files instead of generated output"),
    data: str = typer.Option(None, "--data", "-d", help="Directory to play (overrides --corpus and the default output dir)"),
    pattern: str = typer.Option(None, "--pattern", help="Glob to match (default: gen_*/recon_* for output, *.wav for corpus)"),
    count: int = typer.Option(0, "--count", "-n", help="Max files to play (0 = all)"),
    shuffle: bool = typer.Option(False, "--shuffle", help="Play in random order"),
) -> None:
    """Play WAVs through the system audio player (afplay on macOS, else ffplay)."""
    import random
    import shutil
    import subprocess
    from pathlib import Path

    from kicks.instruments import get_profile

    profile = get_profile(instrument)
    directory = Path(data or (profile.paths.data_dir if corpus else profile.paths.output_dir))

    files = sorted(directory.glob(pattern)) if pattern else sorted(
        p for pat in (["*.wav"] if corpus or data else ["gen_*.wav", "recon_*.wav"])
        for p in directory.glob(pat)
    )
    deduped = list(dict.fromkeys(files))
    if shuffle:
        random.shuffle(deduped)
    if count > 0:
        deduped = deduped[:count]
    if not deduped:
        print(f"No matching .wav files in {directory}")
        raise typer.Exit(1)

    player = shutil.which("afplay")
    args = ("ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet") if not player else ()
    player = player or shutil.which("ffplay")
    if not player:
        print("No audio player found — install ffmpeg (ffplay) or play the files manually:")
        print("\n".join(str(p) for p in deduped[:20]))
        raise typer.Exit(1)

    print(f"Playing {len(deduped)} file(s) from {directory}/")
    for path in deduped:
        print(f"  {path.name}")
        subprocess.run([player, *args, str(path)], check=False)


@app.command()
def sweep(
    instrument: str = INSTRUMENT,
    server: str = typer.Option("http://localhost:8080", "--server", "-s", help="Base URL of a running `kicks serve`"),
    count: int = typer.Option(20, "--count", "-n", help="Number of slider combinations to sample"),
    out: str = typer.Option("output/sweep", "--out", "-o", help="Directory for generated WAVs"),
    seed: int = typer.Option(42, "--seed", help="Random seed for slider sampling"),
    json_out: str = typer.Option("output/sweep_report.json", "--json", help="Report JSON path"),
) -> None:
    """Sweep the REST API slider space and evaluate every result."""
    from kicks.sweep import run_sweep

    run_sweep(
        server=server, instrument=instrument, count=count,
        out_dir=out, seed=seed, json_out=json_out,
    )


@app.command("dsp-presets")
def dsp_presets(instrument: str = INSTRUMENT):
    """Inspect physical control units, ranges and built-in presets."""
    from dataclasses import asdict
    import json
    from kicks.instruments import get_profile
    profile = get_profile(instrument)
    print(json.dumps(asdict(profile.procedural), indent=2))


@app.command("dsp-generate")
def dsp_generate(
    instrument: str = INSTRUMENT,
    count: int = typer.Option(4, "--count", "-n", min=1),
    out: str = typer.Option("output/dsp", "--out", "-o"),
    preset: str = typer.Option(None, "--preset", help="Built-in preset name; inspect with dsp-presets"),
    seed: int = typer.Option(0, "--seed", min=0, max=4294967295),
    param: list[str] = typer.Option(None, "--param", metavar="KEY=VALUE", help="Physical parameter in its own units; repeatable"),
    texture: str = typer.Option(None, "--texture", help="Optional local recording for sample-assisted synthesis"),
    texture_mix: float = typer.Option(.25, "--texture-mix", min=0, max=1),
):
    """Generate seeded 24-bit drum WAVs and reproducible JSON presets; no model needed."""
    from kicks.synthesis.procedural import generate_dsp
    values = {}
    for item in param or []:
        key, sep, value = item.partition('=')
        try:
            if not sep:
                raise ValueError('expected KEY=VALUE')
            values[key] = float(value)
        except ValueError as exc:
            raise typer.BadParameter(f'invalid physical parameter {item!r}: {exc}') from exc
    try:
        paths = generate_dsp(instrument=instrument, count=count, out_dir=out, seed=seed,
                             preset=preset, parameters=values, texture_path=texture, texture_mix=texture_mix)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    for path in paths:
        print(path)


@app.command("benchmark-freeze")
def benchmark_freeze(
    data: str = typer.Option("data", "--data", help="Root containing kicks, snares and hihats"),
    out: str = typer.Option("output/benchmarks/corpus.json", "--out", "-o"),
    registry: str = typer.Option("data/corpus_ids.json", "--registry"),
    groups: str = typer.Option(None, "--groups", help="JSON label overrides keyed by corpus/filename"),
    seed: int = typer.Option(42, "--seed"),
):
    """Hash corpus bytes, group source packs/duplicates, freeze splits and provenance."""
    from collections import Counter
    from kicks.analysis.benchmark import freeze_corpus
    result = freeze_corpus(data, out, registry=registry, groups=groups, seed=seed)
    print(f"Manifest {result['sha256']}: {len(result['rows'])} hits -> {out}")
    print(dict(Counter(r['split'] for r in result['rows'])))
    for warning in result['warnings']:
        print(f"Warning: {warning}")


@app.command("benchmark-dsp")
def benchmark_dsp(
    instrument: str = INSTRUMENT,
    out: str = typer.Option(..., "--out", "-o"),
    settings: int = typer.Option(24, "--settings", min=1),
    seeds: int = typer.Option(3, "--seeds", min=1),
    texture: str = typer.Option(None, "--texture"),
    texture_mix: float = typer.Option(.25, "--texture-mix", min=0, max=1),
):
    """Render physical-control probes, measure integrity and warm/cold latency."""
    import json
    from kicks.analysis.benchmark import run_dsp_benchmark
    result = run_dsp_benchmark(instrument or 'kick', out, settings=settings, seeds=seeds,
                               texture_path=texture, texture_mix=texture_mix)
    print(json.dumps(result['summary'], indent=2))


@app.command("listening-compare")
def listening_compare(
    left: str = typer.Option(..., "--left", help="First benchmark directory"),
    right: str = typer.Option(..., "--right", help="Second benchmark directory with identical conditions"),
    out: str = typer.Option(..., "--out", "-o", help="Use output/fidelity/NAME for dashboard discovery"),
    seed: int = typer.Option(42, "--seed"),
):
    """Prepare blind full-band and HF A/B pairs of matched-condition generations."""
    from kicks.analysis.benchmark import listening_comparison
    result = listening_comparison(left, right, out, seed=seed)
    print(f"{result['summary']['pairs']} blind pairs in {out}/listening; no listening judgments yet")


@app.command("benchmark-audio")
def benchmark_audio(
    generated: str = typer.Option(..., "--generated", "-g"),
    instrument: str = INSTRUMENT,
    out: str = typer.Option(..., "--out", "-o"),
    pattern: str = typer.Option("*.wav", "--pattern"),
    backend: str = typer.Option("external", "--backend"),
    targets: str = typer.Option(None, "--targets", help="Raw descriptor targets keyed by WAV filename"),
    paired_reference: str = typer.Option(None, "--paired-reference", help="Explicit reconstruction sources, with identical filenames"),
):
    """Use the same final-waveform audit for VAE, diffusion or external generators."""
    import json
    from kicks.analysis.benchmark import audit_directory
    report = audit_directory(generated, instrument or 'kick', out=out, pattern=pattern, backend=backend,
                             targets=targets, reference_directory=paired_reference)
    print(json.dumps(report['summary'], indent=2))


@app.command("dsp-fit")
def dsp_fit(
    manifest: str = typer.Option(..., "--manifest"),
    instrument: str = INSTRUMENT,
    out: str = typer.Option(..., "--out", "-o"),
    count: int = typer.Option(8, "--count", "-n", min=1),
    evaluations: int = typer.Option(64, "--evaluations", min=8),
    seed: int = typer.Option(42, "--seed", min=0, max=4294967295),
):
    """Fit physical parameters on the training fold, with a strict per-hit budget."""
    from kicks.synthesis.fitting import fit_corpus
    result = fit_corpus(manifest, instrument or 'kick', out=out, count=count, evaluations=evaluations, seed=seed)
    print(f"Fitted {len(result['fits'])} training hits -> {out}")


@app.command("dsp-sample-bank")
def dsp_sample_bank(
    bank: str = typer.Option(..., "--bank"),
    out: str = typer.Option(..., "--out", "-o"),
    count: int = typer.Option(4, "--count", "-n", min=1),
    seed: int = typer.Option(0, "--seed", min=0, max=4294967295),
    jitter: float = typer.Option(.02, "--jitter", min=0, max=.1),
):
    """Sample the joint fitted parameter bank with bounded local variation."""
    from kicks.synthesis.fitting import sample_bank
    print(f"Wrote {sample_bank(bank, count, out=out, seed=seed, jitter=jitter)} hits -> {out}")


@app.command("codec-audit")
def codec_audit(
    checkpoint: str = typer.Option(..., "--checkpoint", help="Local matched DAC checkpoint; never downloaded automatically"),
    manifest: str = typer.Option(..., "--manifest"),
    instrument: str = INSTRUMENT,
    out: str = typer.Option(..., "--out", "-o"),
    split: str = typer.Option("test", "--split"),
    count: int = typer.Option(8, "--count", "-n", min=1),
):
    """Measure a matched codec's held-out reconstruction ceiling before prior training."""
    from kicks.analysis.codec_audit import audit_codec
    result = audit_codec(checkpoint, manifest, instrument or 'hihat', out=out, split=split, count=count)
    print(f"Audited {len(result['samples'])} {split} hits -> {out}")


@app.command('neural-models')
def neural_models():
    """List implemented local models and optional isolated upstream adapters."""
    import json
    from kicks.nn.research import KINDS
    print(json.dumps({'trainable':list(KINDS),'existing':['vae','diffusion'],
        'external':['stable-audio-3','stable-audio-open-small','rave','audiogen','musicgen'],
        'experimental':True,'weights_are_not_quality_approval':True},indent=2))


@app.command("decoder-train")
def decoder_train(
    cache: str = typer.Option(..., "--cache", help="Directory written by python -m kicks.training.prepare"),
    out: str = typer.Option(..., "--out", help="New candidate directory"),
    steps: int = typer.Option(20000, "--steps", min=1),
    batch_size: int = typer.Option(16, "--batch-size", min=1),
    learning_rate: float = typer.Option(5e-5, "--learning-rate"),
    interval: int = typer.Option(500, "--interval", min=1, help="Optimizer steps per dashboard row"),
    max_minutes: float = typer.Option(120, "--max-minutes", help="Wall-clock budget; training ends cleanly there"),
    latent_noise: float = typer.Option(0.1, "--latent-noise", min=0),
    source: str = typer.Option(None, "--source", help="Continue from this decoder instead of DAC's"),
    dac_weights: str = typer.Option(None, "--dac-weights", help="Also measure this untouched DAC checkpoint as a reference"),
    device: str = typer.Option("cuda", "--device"),
    seed: int = typer.Option(42, "--seed"),
    intent: str = typer.Option(..., "--intent"),
    hypothesis: str = typer.Option(..., "--hypothesis"),
    success_criteria: str = typer.Option(..., "--success-criteria"),
    run_name: str = typer.Option(None, "--run-name"),
    runs_dir: str = typer.Option(None, "--runs-dir"),
) -> None:
    """Fine-tune the shared drum decoder on fixed codec latents."""
    import json
    from kicks.training.latent import train_decoder
    print(json.dumps(train_decoder(
        cache, out=out, steps=steps, batch_size=batch_size, learning_rate=learning_rate, interval=interval,
        max_minutes=max_minutes, latent_noise=latent_noise, source=source, dac_weights=dac_weights, device=device, seed=seed,
        intent=intent, hypothesis=hypothesis, success_criteria=success_criteria, run_name=run_name,
        runs_dir=runs_dir), indent=2))


@app.command("latent-train")
def latent_train(
    cache: str = typer.Option(..., "--cache", help="Directory written by python -m kicks.training.prepare"),
    out: str = typer.Option(..., "--out", help="New candidate directory"),
    instrument: str = INSTRUMENT,
    codec: str = typer.Option(None, "--codec", help="Drum decoder used for the audio checks (default: the cache's DAC decoder)"),
    steps: int = typer.Option(30000, "--steps", min=1),
    batch_size: int = typer.Option(128, "--batch-size", min=1),
    learning_rate: float = typer.Option(2e-4, "--learning-rate"),
    interval: int = typer.Option(500, "--interval", min=1, help="Optimizer steps per dashboard row"),
    listen_every: int = typer.Option(4, "--listen-every", min=1, help="Rows between rendered audio checks"),
    max_minutes: float = typer.Option(120, "--max-minutes", help="Wall-clock budget; training ends cleanly there"),
    width: int = typer.Option(384, "--width"),
    layers: int = typer.Option(12, "--layers"),
    heads: int = typer.Option(6, "--heads"),
    dropout: float = typer.Option(0.1, "--dropout", min=0, max=0.9),
    guidance: float = typer.Option(1.5, "--guidance", min=0, help="Slider guidance used for audio checks and serving"),
    device: str = typer.Option("cuda", "--device"),
    seed: int = typer.Option(42, "--seed"),
    intent: str = typer.Option(..., "--intent"),
    hypothesis: str = typer.Option(..., "--hypothesis"),
    success_criteria: str = typer.Option(..., "--success-criteria"),
    run_name: str = typer.Option(None, "--run-name"),
    runs_dir: str = typer.Option(None, "--runs-dir"),
) -> None:
    """Train a slider-conditioned latent diffusion model for one instrument."""
    import json
    from kicks.training.latent import train_latent
    print(json.dumps(train_latent(
        cache, instrument or "kick", out=out, codec=codec, steps=steps, batch_size=batch_size,
        learning_rate=learning_rate, interval=interval, listen_every=listen_every, max_minutes=max_minutes,
        width=width, layers=layers, heads=heads, dropout=dropout, guidance=guidance, device=device, seed=seed,
        intent=intent, hypothesis=hypothesis, success_criteria=success_criteria, run_name=run_name,
        runs_dir=runs_dir), indent=2))


@app.command('neural-train')
def neural_train(
    kind:str=typer.Option(...,'--kind'),
    manifest:str=typer.Option(...,'--manifest'),
    instrument:str=INSTRUMENT,
    out:str=typer.Option(...,'--out'),
    bank:str=typer.Option(None,'--bank'),
    codec_checkpoint:str=typer.Option(None,'--codec-checkpoint'),
    epochs:int=typer.Option(2,'--epochs',min=1),
    max_steps:int=typer.Option(32,'--max-steps',min=1),
    limit:int=typer.Option(32,'--limit',min=1),
    validation_limit:int=typer.Option(8,'--validation-limit',min=1),
    batch_size:int=typer.Option(2,'--batch-size',min=1),
    learning_rate:float=typer.Option(.001,'--learning-rate',min=.0000001,max=.1),
    seed:int=typer.Option(42,'--seed',min=0,max=4294967295),
    device:str=typer.Option('cpu','--device'),
    intent:str=typer.Option(...,'--intent'),
    hypothesis:str=typer.Option(...,'--hypothesis'),
    success_criteria:str=typer.Option(...,'--success-criteria'),
    run_name:str=typer.Option(None,'--run-name'),
):
    """Train an isolated parameter, DDSP/noise/hybrid, GAN, wave VAE or DAC prior."""
    import json
    from kicks.training.research import train_research
    result=train_research(kind,manifest,instrument or 'kick',out=out,bank=bank,codec_checkpoint=codec_checkpoint,
        epochs=epochs,max_steps=max_steps,limit=limit,validation_limit=validation_limit,batch_size=batch_size,
        learning_rate=learning_rate,seed=seed,device=device,intent=intent,hypothesis=hypothesis,
        success_criteria=success_criteria,run_name=run_name)
    print(json.dumps(result,indent=2))


@app.command('neural-generate')
def neural_generate(
    checkpoint:str=typer.Option(...,'--checkpoint'),
    out:str=typer.Option(...,'--out'),
    instrument:str=INSTRUMENT,
    count:int=typer.Option(8,'--count','-n',min=1),
    seed:int=typer.Option(0,'--seed',min=0,max=4294967295),
    steps:int=typer.Option(None,'--steps',min=1,max=200,help='Sampler steps (default: 10 for latent, 25 otherwise)'),
    target:list[str]=typer.Option(None,'--target',help='Raw descriptor KEY=VALUE; repeatable'),
    codec_checkpoint:str=typer.Option(None,'--codec-checkpoint'),
    conditions:str=typer.Option(None,'--conditions',help='JSON array of complete raw descriptor rows for matched comparisons'),
):
    """Generate candidate WAVs, exact identities and a common final-audio audit."""
    import json
    from pathlib import Path
    from kicks.synthesis.research import generate_research
    targets={}
    for item in target or []:
        key,sep,value=item.partition('=')
        try:
            if not sep: raise ValueError('expected KEY=VALUE')
            targets[key]=float(value)
        except ValueError as exc: raise typer.BadParameter(str(exc)) from exc
    result=generate_research(checkpoint,out=out,instrument=instrument,count=count,seed=seed,steps=steps,
                             targets=targets,codec_checkpoint=codec_checkpoint,
                             conditions=json.loads(Path(conditions).read_text()) if conditions else None)
    print(json.dumps(result['summary'],indent=2))


@app.command('external-generate')
def external_generate(
    spec:str=typer.Option(...,'--spec',help='Versioned local model/prompt job JSON'),
    out:str=typer.Option(...,'--out'),
    python:str=typer.Option(None,'--python',help='Python executable in an isolated upstream model environment'),
):
    """Run local Stable Audio, RAVE or AudioCraft assets in an isolated worker."""
    import json
    import sys
    from kicks.synthesis.external import external_generate as run
    print(json.dumps(run(spec,out=out,python=python or sys.executable)['summary'],indent=2))
