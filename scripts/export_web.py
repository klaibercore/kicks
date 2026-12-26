"""Write the latent drum models as plain files a browser can read.

One file per drum, one for the shared decoder, and ``manifest.json`` with the
shape, type and place of every tensor. Weights are stored the way the shaders in
the portfolio read them: taps, then blocks of four outputs, then inputs, then the four
outputs of the block. Weight normalization is folded into plain weights.

The folder is ready to publish: it also gets the model card, the MIT license and
the notice for DAC, whose decoder this one started from.

A checkpoint also holds measurements of the training corpus (``label_bank``,
``reference``, ``reference_files``). They are left out. Only the 257-point
quantile table behind each slider travels, because the sliders need it.

    uv run python scripts/export_web.py --root models/experiments/latent-v1 --out output/web/latent-v1

Types: ``i8`` keeps 8 bits per weight and one scale per output, ``f16`` half
precision. Biases, scales, tables and the small layers of the condition stay in
``f32``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kicks.audio.constants import AUDIO_LENGTH, SAMPLE_RATE
from kicks.instruments import get_profile

FORMAT = "kicks-latent-web-2"
DRUMS = ("kick", "snare", "hihat")
RATES = (8, 8, 4, 2)


class Writer:
    """Tensors one after the other, each on a four-byte boundary."""

    def __init__(self) -> None:
        self.parts: list[bytes] = []
        self.tensors: dict[str, dict] = {}
        self.size = 0

    def add(self, name: str, values: np.ndarray, kind: str) -> None:
        raw = values.tobytes()
        self.tensors[name] = {"type": kind, "shape": list(values.shape), "at": self.size, "bytes": len(raw)}
        raw += b"\0" * (-len(raw) % 4)
        self.parts.append(raw)
        self.size += len(raw)

    def floats(self, name: str, values: torch.Tensor) -> None:
        self.add(name, values.detach().float().contiguous().numpy().astype("<f4"), "f32")

    def layer(self, name: str, weight: torch.Tensor, bias: torch.Tensor, kind: str) -> None:
        """``weight`` as (taps, inputs, outputs), stored as (taps, outputs / 4, inputs, 4).

        Four inputs of four outputs then lie side by side, so a shader gets them with one read.
        Outputs are padded to a multiple of four.
        """
        weight, bias = weight.detach().float(), bias.detach().float()
        pad = -weight.shape[2] % 4
        if pad:
            weight = torch.nn.functional.pad(weight, (0, pad))
            bias = torch.nn.functional.pad(bias, (0, pad))
        scale = torch.ones_like(bias)
        if kind == "i8":
            scale = weight.abs().amax((0, 1)).clamp_min(1e-12)
            weight = torch.round(weight / scale * 127).clamp(-127, 127)
        taps, inputs, outputs = weight.shape
        blocks = weight.reshape(taps, inputs, outputs // 4, 4).transpose(1, 2).contiguous().numpy()
        self.add(name, blocks.astype("i1" if kind == "i8" else "<f2"), kind)
        self.floats(f"{name}.scale", scale)
        self.floats(f"{name}.bias", bias)

    def save(self, path: Path) -> dict:
        data = b"".join(self.parts)
        path.write_bytes(data)
        return {"file": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "tensors": self.tensors}


def folded(state: dict, name: str) -> torch.Tensor:
    """The plain weight behind ``weight_g * weight_v / |weight_v|``."""
    v, g = state[f"{name}.weight_v"], state[f"{name}.weight_g"]
    return g * v / v.flatten(1).norm(dim=1).reshape(g.shape)


def export_drum(path: Path, out: Path, kind: str) -> tuple[dict, str]:
    meta = torch.load(path, map_location="cpu", weights_only=True)
    if meta.get("kind") != "latent" or int(meta.get("steps_trained", 0)) < 1:
        raise ValueError(f"{path} is not a trained latent checkpoint")
    if meta["sample_rate"] != SAMPLE_RATE or meta["length"] != AUDIO_LENGTH:
        raise ValueError(f"{path} has another audio contract")
    profile = get_profile(meta["instrument"])
    if meta["descriptors"] != profile.descriptor_keys:
        raise ValueError(f"{path} has other sliders than the {profile.name} profile")
    state, shape = meta["model"], meta["architecture"]
    file = Writer()
    for name in ("position", "free", "label_quantiles", "latent_mean", "latent_std"):
        file.floats(name, state[name].squeeze(0) if name == "position" else state[name])
    small = ["time.0", "time.2"] + [f"value.{i}.{j}" for i in range(len(meta["descriptors"])) for j in (0, 2)]
    for name in small:
        file.floats(name, state[f"{name}.weight"])
        file.floats(f"{name}.bias", state[f"{name}.bias"])
    large = ["input"] + [f"blocks.{i}.{part}" for i in range(shape["layers"])
                         for part in ("qkv", "out", "mlp.0", "mlp.3", "modulation")] + ["final", "output"]
    for name in large:
        file.layer(name, state[f"{name}.weight"].T[None], state[f"{name}.bias"], kind)
    record = file.save(out / f"{profile.name}.bin")
    record |= {
        "architecture": {k: shape[k] for k in ("channels", "frames", "width", "layers", "heads")},
        "sliders": [{"key": d.key, "label": d.label} for d in profile.descriptors],
        "guidance": float(meta.get("guidance") or 1), "steps": 10,
        "steps_trained": int(meta["steps_trained"]),
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return record, meta["codec"]["latent_space"]


def export_decoder(path: Path, out: Path, kind: str) -> tuple[dict, str]:
    from kicks.nn.latent import CODEC_KIND

    meta = torch.load(path, map_location="cpu", weights_only=True)
    if meta.get("model_kind") != CODEC_KIND:
        raise ValueError(f"{path} is not a drum decoder")
    state = meta["decoder"]
    file = Writer()
    # The latent space is the fixed projection; a drum model and a decoder must share it.
    digest = hashlib.sha256()
    for name in ("project", "offset"):
        digest.update(state[name].float().numpy().tobytes())

    def conv(name: str, source: str, plain: bool = False) -> None:
        weight = state[f"{source}.weight"] if plain else folded(state, source)
        file.layer(name, weight.permute(2, 1, 0), state[f"{source}.bias"], kind)

    conv("expand", "expand", plain=True)
    conv("entry", "decoder.model.0")
    for stage in range(len(RATES)):
        at = f"decoder.model.{stage + 1}.block"
        file.floats(f"{stage}.up.alpha", state[f"{at}.0.alpha"].flatten())
        file.layer(f"{stage}.up", folded(state, f"{at}.1").permute(2, 0, 1), state[f"{at}.1.bias"], kind)
        for unit in range(3):
            block = f"{at}.{unit + 2}.block"
            file.floats(f"{stage}.{unit}.wide.alpha", state[f"{block}.0.alpha"].flatten())
            conv(f"{stage}.{unit}.wide", f"{block}.1")
            file.floats(f"{stage}.{unit}.point.alpha", state[f"{block}.2.alpha"].flatten())
            conv(f"{stage}.{unit}.point", f"{block}.3")
    file.floats("last.alpha", state["decoder.model.5.alpha"].flatten())
    conv("last", "decoder.model.6")
    record = file.save(out / "decoder.bin")
    record |= {"rates": list(RATES), "steps_trained": int(meta["steps_trained"]),
               "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return record, digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, required=True, help="folder with <drum>-latent/best.pth and drum-decoder/decoder.pth")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--type", choices=("i8", "f16"), default="i8", help="weights of the drum models")
    parser.add_argument("--decoder-type", choices=("i8", "f16"), default="i8")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    decoder, space = export_decoder(args.root / "drum-decoder/decoder.pth", args.out, args.decoder_type)
    manifest = {"format": FORMAT, "license": "MIT", "sample_rate": SAMPLE_RATE, "length": AUDIO_LENGTH,
                "latent_space": space, "decoder": decoder, "drums": {}}
    for drum in DRUMS:
        record, own = export_drum(args.root / f"{drum}-latent/best.pth", args.out, args.type)
        if own != space:
            raise ValueError(f"the {drum} model and the decoder use different latent spaces")
        manifest["drums"][drum] = record
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    shutil.copyfile(ROOT / "docs/model-card.md", args.out / "README.md")
    shutil.copyfile(ROOT / "LICENSE", args.out / "LICENSE")
    (args.out / "NOTICE").write_text(
        "The decoder started from the 44.1 kHz decoder of the Descript Audio Codec (DAC) and was tuned on drums.\n"
        "https://github.com/descriptinc/descript-audio-codec\n\n" + (ROOT / "kicks/nn/DAC_LICENSE").read_text())
    for part in (decoder, *manifest["drums"].values()):
        print(f"{part['file']:12s} {part['bytes'] / 1e6:6.1f} MB  {part['sha256'][:12]}")


if __name__ == "__main__":
    main()
