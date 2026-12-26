"""Local contracts for the standalone Modal training wrapper."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from argparse import Namespace
from hashlib import sha256
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/modal_train.py"
spec = importlib.util.spec_from_file_location("modal_train", SCRIPT)
modal_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(modal_train)


def _fixture(tmp_path: Path):
    data = tmp_path / "data"
    entries = []
    next_id = 1
    for corpus, count in (("kicks", 2), ("snares", 1), ("hihats", 2)):
        directory = data / corpus
        directory.mkdir(parents=True)
        (directory / "SOURCES.md").write_text("license\n")
        for _ in range(count):
            name = f"#{next_id}.wav"
            payload = f"audio-{next_id}".encode()
            (directory / name).write_bytes(payload)
            entries.append({
                "id": next_id, "corpus": corpus, "old": f"old-{next_id}.wav",
                "new": name, "size": len(payload), "sha256": sha256(payload).hexdigest(),
            })
            next_id += 1
    mapping = data / "corpus_ids.json"
    mapping.write_text(json.dumps({
        "version": 1, "applied": True, "next": next_id, "entries": entries,
    }))
    return data, mapping


def test_verify_corpus_tree_checks_names_sizes_hashes_and_sources(tmp_path, monkeypatch):
    data, mapping = _fixture(tmp_path)
    monkeypatch.setattr(modal_train, "EXPECTED_COUNTS", {"kicks": 2, "snares": 1, "hihats": 2})
    result = modal_train.verify_corpus_tree(data, mapping)
    assert result["corpora"]["kicks"]["wav_files"] == 2
    (data / "hihats/#5.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="size differs|SHA-256 differs"):
        modal_train.verify_corpus_tree(data, mapping)


def test_remote_style_verification_allows_missing_sources(tmp_path, monkeypatch):
    data, mapping = _fixture(tmp_path)
    monkeypatch.setattr(modal_train, "EXPECTED_COUNTS", {"kicks": 2, "snares": 1, "hihats": 2})
    for corpus in modal_train.EXPECTED_COUNTS:
        (data / corpus / "SOURCES.md").unlink()

    with pytest.raises(FileNotFoundError, match="missing license record"):
        modal_train.verify_corpus_tree(data, mapping)

    result = modal_train.verify_corpus_tree(
        data,
        mapping,
        require_sources=False,
        hash_workers=3,
    )
    assert all(not corpus["sources"] for corpus in result["corpora"].values())

    with pytest.raises(ValueError, match="hash_workers"):
        modal_train.verify_corpus_tree(data, mapping, hash_workers=0)


def test_safe_paths_and_wrapper_owned_training_flags_are_refused():
    for value in ("/absolute", "../escape", "models/../escape"):
        with pytest.raises(ValueError):
            modal_train.safe_relative_path(value, field="test")
    modal_train.validate_extra_args(["--epochs", "2", "--batch-size=4"])
    with pytest.raises(ValueError, match="owned"):
        modal_train.validate_extra_args(["--data=/wrong"])


def test_build_spec_rejects_empty_tracking_and_unsafe_job_id(monkeypatch):
    monkeypatch.setattr(modal_train, "mapping_digest", lambda: "mapping")
    monkeypatch.setattr(modal_train, "source_digest", lambda: "source")
    base = dict(
        instrument="hihat", gpu="L4", run_name="Smoke", intent="Intent",
        hypothesis="Hypothesis", success_criteria="Criteria",
        model_dir="models/experiments/smoke", resume=None, subset_manifest=None,
        job_id="safe-job", training_args=[], memory_gib=16, cpu=4, commit_interval_seconds=300,
    )
    spec = modal_train.build_spec(Namespace(**base))
    assert spec["job_id"] == "safe-job"
    assert (spec["memory_mib"], spec["cpu"], spec["commit_interval_seconds"]) == (16 * 1024, 4.0, 300)
    with pytest.raises(ValueError, match="commit-interval"):
        modal_train.build_spec(Namespace(**{**base, "commit_interval_seconds": 5}))
    with pytest.raises(ValueError, match="cannot be empty"):
        modal_train.build_spec(Namespace(**{**base, "hypothesis": " "}))
    for job_id in ("../escape", None, ""):
        with pytest.raises(ValueError, match="job-id"):
            modal_train.build_spec(Namespace(**{**base, "job_id": job_id}))
    with pytest.raises(ValueError, match="memory-gib"):
        modal_train.build_spec(Namespace(**{**base, "memory_gib": 256}))


def test_plan_prints_the_data_directory_the_remote_trainer_reads():
    full = {"instrument": "hihat", "corpus": "hihats", "job_id": "j1", "subset": None}
    subset = {**full, "subset": {"files": ["#18104.wav"]}}
    assert modal_train.remote_data_dir(full) == Path("/corpus/hihats")
    assert modal_train.remote_data_dir(subset) == Path("/tmp/kicks-subsets/hihat-j1")


def test_a_restarted_or_reused_job_is_refused(tmp_path):
    spec = {"job_id": "j1", "model_dir": "models/experiments/smoke"}
    modal_train.check_fresh_start(spec, tmp_path)                      # fresh volume

    record = tmp_path / "output/modal/jobs/j1.json"
    record.parent.mkdir(parents=True)
    record.write_text('{"status": "running"}')
    with pytest.raises(RuntimeError, match="restarted attempt"):
        modal_train.check_fresh_start(spec, tmp_path)

    (tmp_path / "models/experiments/smoke/hihat").mkdir(parents=True)
    (tmp_path / "models/experiments/smoke/hihat/diffusion_best.pth").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="new --model-dir"):
        modal_train.check_fresh_start({**spec, "job_id": "j2"}, tmp_path)


def test_trainer_runs_with_periodic_commits_that_never_stop_it(tmp_path):
    commits = []

    def flaky_commit():
        commits.append(1)
        if len(commits) == 1:
            raise OSError("transient")

    sleeper = [sys.executable, "-c", "import time; time.sleep(0.6)"]
    code = modal_train.run_with_commits(sleeper, cwd=tmp_path, env=dict(os.environ),
                                        commit=flaky_commit, interval=0.1)
    assert code == 0 and len(commits) >= 3
    failing = [sys.executable, "-c", "raise SystemExit(3)"]
    assert modal_train.run_with_commits(failing, cwd=tmp_path, env=dict(os.environ),
                                        commit=lambda: None, interval=5) == 3


def test_sync_merge_skips_in_flight_temp_files(tmp_path):
    staged = tmp_path / "staged/run-a"
    staged.mkdir(parents=True)
    (staged / "run.json").write_text("{}")
    (staged / ".run.json.abc123.tmp").write_text("partial")
    (staged / "diffusion_best.pth.tmp").write_bytes(b"partial")
    assert modal_train.merge_downloaded_tree(tmp_path / "staged", tmp_path / "local",
                                             preserve_notes=True) == 1
    assert sorted(p.name for p in (tmp_path / "local/run-a").iterdir()) == ["run.json"]


def test_remote_command_contains_required_tracking_and_destinations():
    spec = {
        "instrument": "hihat", "run_name": "Smoke", "intent": "Test image",
        "hypothesis": "CUDA is faster", "success_criteria": "Two epochs complete",
        "model_dir": "models/experiments/modal-smoke", "resume": None,
        "training_args": ["--epochs", "2"],
    }
    command = modal_train.remote_training_command(spec, Path("/tmp/subset"))
    joined = " ".join(command)
    assert "diffusion-train" in command
    for value in ("Smoke", "Test image", "CUDA is faster", "Two epochs complete"):
        assert value in command
    assert "/results/models/experiments/modal-smoke" in joined
    assert "/results/output/training" in joined


def test_sync_merge_preserves_existing_local_notes(tmp_path):
    staged = tmp_path / "staged/run-a"
    local = tmp_path / "local/run-a"
    staged.mkdir(parents=True)
    local.mkdir(parents=True)
    (staged / "run.json").write_text('{"epoch": 2}')
    (staged / "notes.json").write_text('{"objective": "remote"}')
    (staged / "notes.js").write_text("remote")
    (local / "notes.json").write_text('{"objective": "local"}')
    (local / "notes.js").write_text("local")
    assert modal_train.merge_downloaded_tree(tmp_path / "staged", tmp_path / "local", preserve_notes=True) == 1
    assert json.loads((local / "run.json").read_text()) == {"epoch": 2}
    assert json.loads((local / "notes.json").read_text())["objective"] == "local"
    assert (local / "notes.js").read_text() == "local"


class FakeVolume:
    """Modal's Volume read API over a dict: relative paths, FILE/DIRECTORY entries."""

    def __init__(self, files: dict[str, bytes]):
        self.files = files

    def listdir(self, path, recursive=False):
        prefix = path.strip("/") + "/"
        found = {}
        for name in self.files:
            if not name.startswith(prefix):
                continue
            rest = name[len(prefix):]
            if recursive:
                found[name] = "FILE"
            else:
                head = rest.split("/", 1)[0]
                found[prefix + head] = "FILE" if "/" not in rest else "DIRECTORY"
        if not found:
            raise FileNotFoundError(path)
        return [Namespace(path=p, type=Namespace(name=t)) for p, t in sorted(found.items())]

    def read_file(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        yield self.files[path]


def _run(job_id, epochs):
    history = [{"epoch": e, "val_loss": 0.5 / (e + 1)} for e in range(epochs)]
    return json.dumps({"config": {"execution": {"job_id": job_id}}, "history": history}).encode()


def test_live_sync_mirrors_only_the_jobs_run_record_and_keeps_local_notes(tmp_path):
    volume = FakeVolume({
        "output/training/r-other/run.json": _run("other-job", 3),
        "output/training/r-job/run.json": _run("j1", 3),
        "output/training/r-job/notes.json": b'{"observations": "remote"}',
        "output/modal/jobs/j1.json": b'{"status": "running"}',
        "models/experiments/x/hihat/diffusion_best.pth": b"weights",
    })
    destination = tmp_path / "training"
    (destination / "r-job").mkdir(parents=True)
    (destination / "r-job/notes.json").write_text('{"observations": "local"}')
    state = {}

    info = modal_train.live_sync_once(volume, "j1", state, destination)
    assert info == {"status": "running", "run_dir": "r-job", "epoch": 2, "val_loss": 0.5 / 3}
    assert sorted(p.name for p in destination.iterdir()) == ["r-job"]           # nothing else
    assert "local" in (destination / "r-job/notes.json").read_text()
    assert not list(tmp_path.rglob("*.pth"))                                    # no checkpoints

    volume.files["output/training/r-job/run.json"] = _run("j1", 7)
    volume.files["output/modal/jobs/j1.json"] = b'{"status": "completed"}'
    info = modal_train.live_sync_once(volume, "j1", state, destination)
    assert (info["status"], info["epoch"]) == ("completed", 6)
    assert info["status"] in modal_train.TERMINAL_JOB_STATES


def test_live_sync_waits_for_a_job_that_has_not_committed_yet(tmp_path):
    state = {}
    info = modal_train.live_sync_once(FakeVolume({"output/other": b"x"}), "j1", state, tmp_path)
    assert info == {"status": "waiting", "run_dir": None, "epoch": None, "val_loss": None}
    # A run whose record is not committed yet is looked at again on the next pass.
    volume = FakeVolume({"output/training/r-job/data.js": b""})
    assert modal_train.find_job_run(volume, "j1", state.setdefault("known", {})) is None
    volume.files["output/training/r-job/run.json"] = _run("j1", 1)
    assert modal_train.find_job_run(volume, "j1", state["known"]) == "r-job"


def test_live_keeps_watching_through_a_network_drop(tmp_path, monkeypatch, capsys):
    calls = []

    def flaky(volume, job_id, state, destination):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("nodename nor servname provided, or not known")
        return {"status": "completed", "run_dir": None, "epoch": None, "val_loss": None}

    monkeypatch.setattr(modal_train, "live_sync_once", flaky)
    monkeypatch.setattr(modal_train, "modal", Namespace(Volume=Namespace(from_name=lambda *a, **k: object())))
    monkeypatch.setattr(modal_train.time, "sleep", lambda seconds: None)
    args = Namespace(confirm_cloud=True, job_id="j1", interval=10, max_minutes=5, final_sync=False)
    assert modal_train.command_live(args) == 0
    out = capsys.readouterr().out
    assert len(calls) == 2
    assert "poll failed (OSError" in out and "connection back" in out and "job ended" in out


def test_a_hung_poll_restarts_the_mirror_but_a_finished_one_does_not():
    restarted = []
    modal_train.restart_when_stuck({"since": time.monotonic()}, limit=0.1, restart=lambda: restarted.append(1)).join(2)
    assert restarted == [1]
    modal_train.restart_when_stuck({"since": None}, limit=0.1, restart=lambda: restarted.append(2)).join(0.4)
    assert restarted == [1]


def test_a_truncated_download_is_retried_and_then_refused(tmp_path):
    from types import SimpleNamespace
    entry = SimpleNamespace(path="m/best.pth", type=SimpleNamespace(name="FILE"), size=4, mtime=1)

    class Volume:
        def __init__(self, replies):
            self.replies = replies

        def listdir(self, *_, **__):
            return [entry]

        def read_file(self, _):
            return [self.replies.pop(0)]

    assert modal_train.download_volume_tree(Volume([b"12", b"1234"]), "m", tmp_path) == 1
    assert (tmp_path / "best.pth").read_bytes() == b"1234"
    with pytest.raises(OSError, match="2 of 4 bytes"):
        modal_train.download_volume_tree(Volume([b"12"] * 3), "m", tmp_path)


def test_an_interrupted_cloud_call_reports_that_nothing_was_recorded():
    assert modal_train.completed({"ok": True}, "x") == {"ok": True}
    with pytest.raises(RuntimeError, match="interrupted before Modal returned the image test"):
        modal_train.completed(None, "the image test")


def test_the_runtime_path_excludes_the_project_venv():
    assert str(modal_train.PROJECT_PYTHON.parent) not in modal_train.SYSTEM_PATH.split(":")
    assert modal_train.SYSTEM_PATH.split(":")[0] == "/usr/local/bin"


def test_cloud_commands_require_an_explicit_per_step_confirmation():
    with pytest.raises(ValueError, match="--confirm-cloud"):
        modal_train.require_cloud_confirmation(Namespace(confirm_cloud=False))
    modal_train.require_cloud_confirmation(Namespace(confirm_cloud=True))


def _spec_args(**changes):
    base = dict(
        trainer="latent", instrument="snare", gpu="A10", run_name="n", intent="i", hypothesis="h",
        success_criteria="s", model_dir="models/experiments/x", resume=None, codec=None, subset_manifest=None,
        job_id="j", training_args=["--", "--steps", "10"], memory_gib=16, cpu=4, commit_interval_seconds=60, timeout_hours=1.5,
    )
    return Namespace(**{**base, **changes})


def test_latent_and_decoder_launches_read_the_cache_and_carry_a_time_limit(monkeypatch):
    monkeypatch.setattr(modal_train, "mapping_digest", lambda: "mapping")
    monkeypatch.setattr(modal_train, "source_digest", lambda: "source")
    spec = modal_train.build_spec(_spec_args())
    command = modal_train.remote_training_command(spec, None)
    assert spec["timeout_seconds"] == 5400 and "latent-train" in command and command[-2:] == ["--steps", "10"]
    assert command[command.index("--cache") + 1].endswith("cache/drum-latents-v1")
    decoder = modal_train.build_spec(_spec_args(trainer="decoder", instrument="drums"))
    assert decoder["corpus"] is None and "decoder-train" in modal_train.remote_training_command(decoder, None)
    for wrong in (dict(trainer="decoder"), dict(instrument="drums"), dict(resume="models/a.pth"), dict(timeout_hours=30),
                  dict(training_args=["--", "--cache", "/elsewhere"])):
        with pytest.raises(ValueError):
            modal_train.build_spec(_spec_args(**wrong))


def test_a_checkout_without_wavs_relies_on_the_uploaded_corpus_but_needs_the_record(tmp_path, monkeypatch):
    data, mapping = _fixture(tmp_path)
    monkeypatch.setattr(modal_train, "ROOT", tmp_path)
    monkeypatch.setattr(modal_train, "EXPECTED_COUNTS", {"kicks": 2, "snares": 1, "hihats": 2})
    monkeypatch.setattr(modal_train, "load_mapping", lambda path=mapping: json.loads(Path(path).read_text()))
    monkeypatch.setattr(modal_train, "mapping_digest", lambda path=mapping: "digest")
    monkeypatch.setattr(modal_train, "MAPPING", mapping)
    assert modal_train.local_corpus_present()                              # a partial copy must still verify
    for corpus in ("kicks", "snares", "hihats"):
        for path in (data / corpus).iterdir():
            path.unlink()
        (data / corpus).rmdir()
    assert modal_train.verify_local_corpus()["corpora"] is None
    with pytest.raises(ValueError, match="never replaced"):
        modal_train.command_rebuild_mapping(Namespace(confirm_cloud=True))
