"""Latent diffusion for one-shots: a drum codec and a slider-conditioned prior.

Two models, trained separately and at the same time:

* :class:`DrumCodec` compresses a hit to 128 frames of ``channels`` latents. The
  encoder is DAC's pretrained 44.1 kHz encoder followed by a fixed linear
  projection onto the subspace DAC's own quantizer uses, so the latents are
  continuous and never change. Only the decoder is fine-tuned on drums. Because
  the latents are fixed, the priors below can train while the decoder does.
* :class:`LatentDenoiser` is a diffusion transformer over those 128 frames,
  trained by flow matching. Every slider has its own embedding of the value's
  *corpus quantile* and its own dropout, so a long-tailed descriptor such as
  decay uses its whole slider and any subset of sliders can be left free.

``x_t = (1 - t) * x + t * noise``; the network predicts ``noise - x``.
Sampling is deterministic: the same seed and sliders give the same latents.
"""
from __future__ import annotations

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..audio.constants import AUDIO_LENGTH
from ..instruments import get_profile

HOP = 512
FRAMES = AUDIO_LENGTH // HOP
DAC_CHANNELS = 1024
CODEC_KIND = "drum_codec_v1"
#: Points of the per-descriptor corpus quantile function kept in a checkpoint.
QUANTILES = 257
#: Samples faded (23 ms) and silenced (3 ms) at the end of the decoder's window.
EDGE_FADE, EDGE_ZERO = 1024, 128
#: A later start than this is heard as lag when a pad is played.
LATE_MS = 10.0


class DrumCodec(nn.Module):
    """DAC encoder + fixed linear bottleneck + fine-tunable DAC decoder."""

    def __init__(self, channels: int = 72, with_encoder: bool = True):
        super().__init__()
        from dac.model.dac import Decoder, Encoder

        self.channels = channels
        self.encoder = Encoder(64, [2, 4, 8, 8], DAC_CHANNELS) if with_encoder else None
        self.register_buffer("project", torch.zeros(channels, DAC_CHANNELS))
        self.register_buffer("offset", torch.zeros(channels))
        self.expand = nn.Conv1d(channels, DAC_CHANNELS, 1)
        self.decoder = Decoder(DAC_CHANNELS, 1536, [8, 8, 4, 2])

    @torch.no_grad()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        """``(B, 1, T)`` audio to normalized ``(B, channels, T / 512)`` latents."""
        if self.encoder is None:
            raise RuntimeError("this codec was loaded for decoding only")
        z = self.encoder(audio)
        return torch.einsum("cd,bdt->bct", self.project, z) + self.offset[None, :, None]

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.expand(latents))

    def decoder_state(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("encoder.")}


def latent_space_id(codec: DrumCodec) -> str:
    """Identity of the fixed latent space; a prior and a decoder must share it."""
    digest = hashlib.sha256()
    for buffer in (codec.project, codec.offset):
        digest.update(buffer.detach().cpu().float().numpy().tobytes())
    return digest.hexdigest()


def load_drum_codec(path, device="cpu", with_encoder: bool = False) -> DrumCodec:
    meta = torch.load(path, map_location="cpu", weights_only=True)
    if meta.get("model_kind") != CODEC_KIND:
        raise ValueError("not a drum codec checkpoint")
    codec = DrumCodec(meta["channels"], with_encoder=with_encoder)
    state = dict(meta["decoder"])
    if with_encoder:
        if "encoder" not in meta:
            raise ValueError("this codec file has no encoder")
        state.update({f"encoder.{k}": v for k, v in meta["encoder"].items()})
    codec.load_state_dict(state)
    return codec.eval().requires_grad_(False).to(device)


def finish_drums(audio: torch.Tensor, peak: float = 0.9) -> torch.Tensor:
    """Decoder output ``(B, 1, T)`` to playable hits; the only finishing path.

    Training checks, the audit and the studio all call this, so what is measured
    is what is heard. In order: fade the edge burst the decoder leaves in the last
    samples of its window, scale to the training peak, gate the inaudible residue
    to the digital silence corpus hits end in (the gate every vocoder render
    gets), and trim hits that begin late. The mean is left alone on purpose:
    subtracting it from a one-shot puts an offset into the silence after it.
    """
    from ..audio.vocoder import gate_tail

    audio = audio.float().clone()
    edge = min(EDGE_FADE, audio.shape[-1])
    audio[..., -edge:] *= torch.linspace(1, 0, edge, device=audio.device).square()
    audio[..., -EDGE_ZERO:] = 0
    audio = audio * (peak / audio.abs().amax(-1, keepdim=True).clamp_min(1e-6))
    return torch.stack([_start_on_time(hit) for hit in gate_tail(audio[:, 0])])[:, None]


def start_ms(hit: torch.Tensor) -> float:
    """When a ``(T,)`` hit begins: the first sample within 30 dB of its peak."""
    level = hit.abs()
    return int((level > level.max() * 10 ** (-30 / 20)).float().argmax()) / 44.1


def _start_on_time(hit: torch.Tensor, limit_ms: float = LATE_MS, preroll_ms: float = 2.0) -> torch.Tensor:
    """Trim one ``(T,)`` hit that begins late, so a pad answers when it is played.

    Some corpus recordings start with a pause and the model learned to make a few
    like that.
    """
    begins = start_ms(hit)
    if begins <= limit_ms:
        return hit
    cut = round((begins - preroll_ms) * 44.1)
    trimmed = F.pad(hit[cut:], (0, cut))
    trimmed[:44] *= torch.linspace(0, 1, 44, device=hit.device)
    return trimmed


def _modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class Block(nn.Module):
    """Pre-norm transformer block with zero-initialized adaptive modulation."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, width * 3)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(approximate="tanh"),
                                 nn.Dropout(dropout), nn.Linear(width * 4, width))
        self.modulation = nn.Linear(width, width * 6)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, condition):
        a, b, c, d, e, f = self.modulation(F.silu(condition)).chunk(6, 1)
        batch, frames, width = x.shape
        q, k, v = self.qkv(_modulate(self.norm1(x), a, b)).reshape(
            batch, frames, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        x = x + c[:, None] * self.out(h.transpose(1, 2).reshape(batch, frames, width))
        return x + f[:, None] * self.mlp(_modulate(self.norm2(x), d, e))


class LatentDenoiser(nn.Module):
    """Slider-conditioned flow-matching transformer over drum codec latents."""

    def __init__(self, instrument="kick", channels: int = 72, frames: int = FRAMES,
                 width: int = 384, layers: int = 12, heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.instrument = instrument
        self.n_descriptors = len(get_profile(instrument).descriptors)
        self.channels, self.frames = channels, frames
        self.register_buffer("label_mean", torch.zeros(self.n_descriptors))
        self.register_buffer("label_std", torch.ones(self.n_descriptors))
        self.register_buffer("label_quantiles", torch.linspace(0, 1, QUANTILES).repeat(self.n_descriptors, 1))
        # Per-instrument latent scale; training and sampling happen in unit variance.
        self.register_buffer("latent_mean", torch.zeros(1, channels, 1))
        self.register_buffer("latent_std", torch.ones(1, channels, 1))
        self.label_bank = None
        self.input = nn.Linear(channels, width)
        self.position = nn.Parameter(torch.randn(1, frames, width) * 0.02)
        self.time = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
        self.register_buffer("time_frequencies", torch.exp(torch.linspace(0, math.log(1000), 64)))
        features = 13  # the quantile itself plus six sine/cosine octaves
        self.value = nn.ModuleList(
            nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Linear(width, width))
            for _ in range(self.n_descriptors))
        self.free = nn.Parameter(torch.randn(self.n_descriptors, width) * 0.02)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final = nn.Linear(width, width * 2)
        self.output = nn.Linear(width, channels)
        for layer in (self.final, self.output):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def set_labels(self, labels: torch.Tensor) -> None:
        if labels.ndim != 2 or labels.shape[1] != self.n_descriptors or not len(labels) or not torch.isfinite(labels).all():
            raise ValueError("invalid training label bank")
        rows = labels.detach().float().cpu()
        self.label_bank = rows
        self.label_mean.copy_(rows.mean(0))
        self.label_std.copy_(rows.std(0, unbiased=False).clamp_min(1e-3))
        self.label_quantiles.copy_(torch.quantile(rows, torch.linspace(0, 1, QUANTILES), dim=0).T)

    def set_latents(self, latents: torch.Tensor) -> None:
        self.latent_mean.copy_(latents.float().mean((0, 2), keepdim=True))
        self.latent_std.copy_(latents.float().std((0, 2), keepdim=True).clamp_min(1e-3))

    def normalize(self, latents: torch.Tensor) -> torch.Tensor:
        return (latents - self.latent_mean) / self.latent_std

    def quantile(self, labels: torch.Tensor) -> torch.Tensor:
        """Where each raw descriptor value sits in the training corpus, in [0, 1]."""
        table = self.label_quantiles
        values = labels.T.contiguous()
        upper = torch.searchsorted(table.contiguous(), values).clamp(1, table.shape[1] - 1)
        low, high = table.gather(1, upper - 1), table.gather(1, upper)
        inside = ((values - low) / (high - low).clamp_min(1e-9)).clamp(0, 1)
        return ((upper - 1 + inside) / (table.shape[1] - 1)).T.to(labels.dtype)

    def condition(self, labels, keep=None):
        q = self.quantile(labels)
        octaves = 2.0 ** torch.arange(6, device=q.device, dtype=q.dtype)
        angles = q[..., None] * octaves * math.pi
        features = torch.cat((q[..., None] * 2 - 1, angles.sin(), angles.cos()), -1)
        values = torch.stack([layer(features[:, i]) for i, layer in enumerate(self.value)], 1)
        if keep is not None:
            values = torch.where(keep[..., None], values, self.free[None].to(values.dtype))
        return values.sum(1)

    def forward(self, x, t, labels, keep=None):
        """``keep`` is a ``(B, descriptors)`` mask; a False slider is left free."""
        angles = t[:, None] * self.time_frequencies
        condition = self.time(torch.cat((angles.sin(), angles.cos()), 1)) + self.condition(labels, keep)
        h = self.input(x.transpose(1, 2)) + self.position
        for block in self.blocks:
            h = block(h, condition)
        shift, scale = self.final(F.silu(condition)).chunk(2, 1)
        return self.output(_modulate(self.norm(h), shift, scale)).transpose(1, 2)

    @torch.no_grad()
    def sample(self, labels, seed=0, steps: int = 25, guidance: float = 1.0, keep=None):
        """Deterministic Heun walk from seeded noise to drum codec latents."""
        if not 1 <= steps <= 200:
            raise ValueError("steps must be in [1, 200]")
        seeds = [seed + i for i in range(len(labels))] if isinstance(seed, int) else list(seed)
        x = torch.stack([torch.randn(self.channels, self.frames, generator=torch.Generator().manual_seed(s))
                         for s in seeds]).to(labels)

        def velocity(x, level):
            t = level.expand(len(x))
            v = self(x, t, labels, keep)
            if guidance == 1.0:
                return v
            free = self(x, t, labels, torch.zeros(len(x), self.n_descriptors, dtype=torch.bool, device=x.device))
            return free + guidance * (v - free)

        levels = torch.linspace(1, 0, steps + 1, device=x.device, dtype=x.dtype)
        for i in range(steps):
            step = levels[i + 1] - levels[i]
            v = velocity(x, levels[i])
            ahead = x + step * v
            # The last step is plain Euler: at t = 0 there is nothing left to correct.
            x = ahead if i == steps - 1 else x + step * 0.5 * (v + velocity(ahead, levels[i + 1]))
        return x * self.latent_std + self.latent_mean
