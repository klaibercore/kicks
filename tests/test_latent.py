"""Latent family: slider mapping, replay, bounded training, engine and decoder binding."""
import json

import numpy as np
import pytest
import torch

from kicks.instruments import get_profile
from kicks.nn import latent as latent_module
from kicks.nn.latent import CODEC_KIND, LatentDenoiser, latent_space_id
from kicks.synthesis.research import ResearchEngine
from kicks.training import latent as training
from kicks.training.prepare import fold


class TinyCodec(torch.nn.Module):
    """DrumCodec's interface without DAC's 76 million weights."""

    def __init__(self, channels=8, with_encoder=False):
        super().__init__()
        self.channels = channels
        self.register_buffer("project", torch.eye(channels))
        self.register_buffer("offset", torch.zeros(channels))
        self.expand = torch.nn.Conv1d(channels, 512, 1)

    def decode(self, z):
        return torch.tanh(self.expand(z)).transpose(1, 2).reshape(len(z), 1, -1)

    def decoder_state(self):
        return self.state_dict()


def tiny(instrument="hihat", **kw):
    model = LatentDenoiser(instrument, **{**dict(channels=8, frames=128, width=24, layers=2, heads=2, dropout=0), **kw})
    model.set_labels(torch.rand(64, 5) * torch.tensor([1., 10., 5., 3., 400.]))
    return model


def test_sliders_are_embedded_by_corpus_quantile():
    model = tiny()
    q = model.quantile(model.label_bank)
    ranks = model.label_bank.argsort(0).argsort(0).float() / 63
    torch.testing.assert_close(q, ranks, atol=0.02, rtol=0)
    assert model.quantile(torch.full((1, 5), 1e9)).eq(1).all() and model.quantile(torch.full((1, 5), -1e9)).eq(0).all()


def test_sampling_replays_and_responds_to_sliders_and_free_ones_are_ignored():
    torch.manual_seed(0)
    model = tiny().eval()
    for p in model.parameters():                      # leave the zero-initialized output
        torch.nn.init.normal_(p, std=0.05)
    a, b = model.label_bank[:1], model.label_bank[1:2]
    first = model.sample(a, seed=3, steps=3)
    torch.testing.assert_close(first, model.sample(a, seed=3, steps=3), rtol=0, atol=0)
    assert not torch.equal(first, model.sample(a, seed=4, steps=3))
    assert not torch.equal(first, model.sample(b, seed=3, steps=3))
    free = torch.zeros(1, 5, dtype=torch.bool)
    torch.testing.assert_close(model.sample(a, seed=3, steps=3, keep=free), model.sample(b, seed=3, steps=3, keep=free))
    with pytest.raises(ValueError):
        model.sample(a, steps=0)


def test_an_edge_burst_does_not_hold_the_tail_gate_open():
    hit = torch.zeros(1, 1, 65536)
    hit[..., :4000] = torch.sin(torch.arange(4000) * 0.05) * torch.linspace(1, 0, 4000)
    hit += 5e-5 * torch.randn(hit.shape, generator=torch.Generator().manual_seed(0))      # -86 dB residue
    hit[..., -24:] += 0.017 * torch.tensor([1.0, -1.0]).repeat(12)                         # what the decoder leaves
    clean = latent_module.finish_drums(hit)
    assert clean[..., 12000:].abs().max() == 0 and abs(float(clean.abs().max()) - 0.9) < 1e-3


def test_only_late_hits_are_trimmed_and_the_length_is_kept():
    burst = torch.linspace(1, 0, 2000)
    late, prompt = torch.zeros(1, 1, 65536), torch.zeros(1, 1, 65536)
    late[..., 5000:7000] = burst
    prompt[..., 100:2100] = burst
    moved, kept = latent_module.finish_drums(torch.cat([late, prompt]))
    assert moved.shape == (1, 65536) and 88 <= int(moved[0].argmax()) <= 90
    assert int(kept[0].argmax()) == 100


def test_finished_hits_end_in_true_silence_despite_an_offset():
    hit = torch.zeros(1, 1, 65536)
    hit[..., :3000] = torch.linspace(1, 0, 3000)                        # one-sided, so its mean is not zero
    assert latent_module.finish_drums(hit)[..., 12000:].abs().max() == 0


def test_identical_files_share_a_fold():
    names = {fold(f"{i:08x}" + "0" * 56) for i in range(300)}
    assert names == {"train", "validation", "test"}
    assert fold("0000000a" + "f" * 56) == fold("0000000a" + "f" * 56)


def test_silence_scores_the_same_when_the_reference_comes_from_another_cpu():
    from kicks.analysis.evaluation import reference_from_rows, score_sample
    profile = get_profile("hihat")
    rng = np.random.default_rng(1)
    rows = {k: rng.random(200) + 1 for k in profile.metric_keys}
    rows["noise_floor_db"] = np.r_[np.full(198, -120.0), -60.0, -50.0]
    reference = reference_from_rows(rows, 200, profile)
    hit = {k: float(np.median(v)) for k, v in rows.items()}
    same = score_sample("a", hit, reference, profile)
    nudged = score_sample("b", {**hit, "noise_floor_db": float(np.nextafter(-120.0, 0)) + 1e-12}, reference, profile)
    assert nudged.score == same.score


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(latent_module, "DrumCodec", TinyCodec)
    root, profile = tmp_path / "cache", get_profile("hihat")
    (root / "hihat").mkdir(parents=True)
    rng = np.random.default_rng(0)
    envelope = np.exp(-np.arange(65536) / 4000)
    audio = rng.standard_normal((24, 65536)) * envelope
    np.save(root / "hihat/audio.npy", (audio / abs(audio).max(1, keepdims=True) * 29000).astype(np.int16))
    np.save(root / "hihat/labels.npy", rng.random((24, 5)).astype(np.float32))
    np.save(root / "hihat/latents.npy", rng.standard_normal((24, 8, 128)).astype(np.float16))
    metrics = {k: (rng.random(40) + 1).tolist() for k in profile.metric_keys}
    (root / "hihat/reference.json").write_text(json.dumps({"metrics": metrics, "n_files": 40}))
    (root / "hihat/index.json").write_text(json.dumps({
        "descriptors": profile.descriptor_keys, "folds": ["train"] * 16 + ["validation"] * 6 + ["test"] * 2}))
    torch.save({"model_kind": CODEC_KIND, "channels": 8, "decoder": TinyCodec().state_dict()}, root / "codec_base.pth")
    return root


def test_bounded_training_saves_playable_samples_and_a_servable_checkpoint(cache, tmp_path):
    out = tmp_path / "root/hihat-latent"
    result = training.train_latent(cache, "hihat", out=out, steps=4, interval=2, listen_every=2, batch_size=4,
                                   width=24, layers=1, heads=2, eval_hits=4, eval_steps=2, device="cpu",
                                   run_name="t", intent="i", hypothesis="h", success_criteria="s", runs_dir=tmp_path / "runs")
    run = tmp_path / "runs" / result["run_id"]
    record = json.loads((run / "run.json").read_text())
    assert record["status"] == "completed" and [r["steps"] for r in record["history"]] == [0, 2, 4]
    assert "control_correlation" in record["history"][-1] and "corpus_score" in record["history"][-1]
    sets = json.loads((run / "samples/samples.json").read_text())
    assert sets[-1]["steps"] == 4 and all((run / "samples" / c["file"]).is_file() for c in sets[-1]["clips"])

    with pytest.raises(FileNotFoundError, match="decoder"):
        ResearchEngine(out / "best.pth")
    shared = tmp_path / "root/drum-decoder"
    shared.mkdir()
    (shared / "decoder.pth").write_bytes((cache / "codec_base.pth").read_bytes())
    engine = ResearchEngine(out / "best.pth")
    stored = json.loads((cache / "hihat/reference.json").read_text())["metrics"]
    np.testing.assert_allclose(engine.metadata["reference"]["attack_ms"].numpy(), stored["attack_ms"], rtol=1e-6)  # unsorted
    a, targets = engine.render(seed=5, steps=2)
    b, _ = engine.render(seed=5, steps=2)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (65536,) and abs(a).max() <= 0.900001 and engine.reference is not None and targets.shape == (5,)


def test_a_decoder_from_another_latent_space_is_refused(cache, tmp_path):
    out = tmp_path / "root/hihat-latent"
    training.train_latent(cache, "hihat", out=out, steps=1, interval=1, listen_every=1, batch_size=2, width=24, layers=1,
                          heads=2, eval_hits=3, eval_steps=1, device="cpu", intent="i", hypothesis="h",
                          success_criteria="s", runs_dir=tmp_path / "runs")
    other = TinyCodec()
    other.offset.fill_(1)
    assert latent_space_id(other) != latent_space_id(TinyCodec())
    torch.save({"model_kind": CODEC_KIND, "channels": 8, "decoder": other.state_dict()}, out / "decoder.pth")
    with pytest.raises(ValueError, match="latent spaces"):
        ResearchEngine(out / "best.pth")


@pytest.mark.parametrize("available, kind, expected", [
    ("cuda", "latent", "cuda"), ("cuda", "hybrid", "cuda"),
    ("mps", "latent", "mps"), ("mps", "hybrid", "cpu"), ("cpu", "latent", "cpu"),
])
def test_the_studio_prefers_cuda_then_mps_then_cpu(monkeypatch, available, kind, expected):
    from kicks.api import state
    monkeypatch.delenv("KICKS_RESEARCH_DEVICE", raising=False)
    monkeypatch.setattr(state, "get_device", lambda: torch.device(available))
    assert state.research_device(kind) == expected
    monkeypatch.setenv("KICKS_RESEARCH_DEVICE", "cpu")
    assert state.research_device(kind) == "cpu"
