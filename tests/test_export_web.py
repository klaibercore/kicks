"""The browser export: weights survive it, and nothing about the corpus travels with them."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from kicks.audio.constants import AUDIO_LENGTH, SAMPLE_RATE
from kicks.instruments import get_profile
from kicks.nn.latent import LatentDenoiser

spec = importlib.util.spec_from_file_location("export_web", Path(__file__).resolve().parents[1] / "scripts/export_web.py")
export_web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_web)


def checkpoint(path):
    shape = dict(channels=8, frames=128, width=24, layers=2, heads=2, dropout=0.0)
    model = LatentDenoiser("snare", **shape)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    bank = torch.rand(64, 5)
    model.set_labels(bank)
    torch.save({"kind": "latent", "instrument": "snare", "descriptors": get_profile("snare").descriptor_keys,
                "sample_rate": SAMPLE_RATE, "length": AUDIO_LENGTH, "architecture": shape, "model": model.state_dict(),
                "label_bank": bank, "reference": {"decay_ms": torch.rand(9)}, "reference_files": ["secret-name.wav"],
                "steps_trained": 3, "guidance": 1.5, "codec": {"latent_space": "abc"}}, path)
    return model


def read(folder, record, name):
    entry = record["tensors"][name]
    raw = (folder / record["file"]).read_bytes()[entry["at"]:entry["at"] + entry["bytes"]]
    return np.frombuffer(raw, {"f32": "<f4", "f16": "<f2", "i8": "i1"}[entry["type"]]).reshape(entry["shape"])


@pytest.mark.parametrize("kind, tolerance", [("i8", 1 / 254), ("f16", 1e-3)])
def test_a_layer_comes_back_from_blocks_of_four_outputs(tmp_path, kind, tolerance):
    model = checkpoint(tmp_path / "best.pth")
    record, space = export_web.export_drum(tmp_path / "best.pth", tmp_path, kind)
    assert space == "abc" and record["guidance"] == 1.5 and [s["key"] for s in record["sliders"]] == get_profile("snare").descriptor_keys
    weight = model.blocks[1].qkv.weight.detach().T[None].numpy()
    scale = read(tmp_path, record, "blocks.1.qkv.scale")
    blocks = read(tmp_path, record, "blocks.1.qkv").astype(np.float32)
    assert blocks.shape == (1, 18, 24, 4)
    stored = blocks.transpose(0, 2, 1, 3).reshape(1, 24, 72) * (scale / 127 if kind == "i8" else 1)
    assert stored.shape == weight.shape == (1, 24, 72)
    assert (np.abs(stored - weight) <= np.abs(weight).max((0, 1)) * tolerance * 1.001 + 1e-7).all()
    np.testing.assert_array_equal(read(tmp_path, record, "blocks.1.qkv.bias"), model.blocks[1].qkv.bias.detach().numpy())


def test_corpus_measurements_stay_behind(tmp_path):
    checkpoint(tmp_path / "best.pth")
    record, _ = export_web.export_drum(tmp_path / "best.pth", tmp_path, "i8")
    assert not {"label_bank", "reference", "reference_files"} & set(record["tensors"])
    assert b"secret-name" not in (tmp_path / record["file"]).read_bytes() and "secret-name" not in json.dumps(record)


def test_weight_normalization_is_folded():
    layer = torch.nn.utils.weight_norm(torch.nn.ConvTranspose1d(6, 4, 8, 4))
    with torch.no_grad():
        layer.weight_g.mul_(1.7)
        layer(torch.zeros(1, 6, 3))
    torch.testing.assert_close(export_web.folded({f"up.{k}": v for k, v in layer.state_dict().items()}, "up"), layer.weight.detach())


def test_outputs_are_padded_to_four():
    file = export_web.Writer()
    file.layer("last", torch.ones(7, 96, 1), torch.ones(1), "i8")
    assert file.tensors["last"]["shape"] == [7, 1, 96, 4] and file.tensors["last.bias"]["shape"] == [4] and file.size % 4 == 0
