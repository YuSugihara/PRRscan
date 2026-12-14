"""Unit tests for TMbedBackend native Apple MPS execution and cache clearing."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest
import torch

from prrscan.topology import tmbed as tmbed_mod
from prrscan.topology.tmbed import TMbedBackend


def test_tmbed_mps_calls_empty_cache_periodically_and_at_end(monkeypatch: pytest.MonkeyPatch) -> None:
    empty_calls: list[str] = []
    sync_calls: list[str] = []

    class FakeTokenizer:
        def batch_encode_plus(self, seq_strs: list[str], padding: str = "longest", add_special_tokens: bool = True):
            max_len = max(len(s.split()) for s in seq_strs)
            return {
                "input_ids": [[1] * (max_len + 1) for _ in seq_strs],
                "attention_mask": [[1] * (max_len + 1) for _ in seq_strs],
            }

    class FakeEncoder:
        def __call__(self, input_ids, attention_mask):
            bsz, seqlen = input_ids.shape
            return SimpleNamespace(last_hidden_state=torch.zeros((bsz, seqlen, 8), dtype=torch.float32))

    class FakeCNN:
        def __call__(self, emb, mask):
            bsz, seqlen, _ = emb.shape
            return torch.zeros((bsz, 5, seqlen), dtype=torch.float32)

    class FakeDecoder:
        def __call__(self, probs, mask):
            bsz, _, seqlen = probs.shape
            # Class 4 -> 'S', 6 -> 'o'
            out = torch.full((bsz, seqlen), 6, dtype=torch.uint8)
            out[:, :3] = 4
            return out

    fake_mps = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: sync_calls.append("sync"),
        empty_cache=lambda: empty_calls.append("empty"),
    )
    monkeypatch.setattr(tmbed_mod, "_mps_available", lambda: True)
    monkeypatch.setattr(torch.backends, "mps", fake_mps, raising=False)
    monkeypatch.setattr(torch, "mps", fake_mps, raising=False)

    backend = TMbedBackend(use_gpu=True, batch_size=10, empty_cache_every=2)
    # Bypass model loading and supply CPU-backed tensors cleanly by redirecting torch.device("mps") -> "cpu"
    orig_device = torch.device
    monkeypatch.setattr(torch, "device", lambda name: orig_device("cpu") if name == "mps" else orig_device(name))
    backend._mps_initialized = True
    backend._tok = FakeTokenizer()
    backend._enc = FakeEncoder()
    backend._cnn_models = [FakeCNN()]
    backend._decoder = FakeDecoder()

    # 3 proteins each length 10 with batch_size=10 -> 3 batches; empty_cache_every=2 -> batch 2 + final cleanup = 2 calls
    seqs = {
        "p1": "M" * 10,
        "p2": "A" * 10,
        "p3": "L" * 10,
    }
    res = backend.predict(seqs)

    assert set(res.keys()) == {"p1", "p2", "p3"}
    assert all(r.backend == "tmbed_mps" and r.has_sp for r in res.values())
    assert len(empty_calls) == 2
    assert len(sync_calls) == 2


def test_tmbed_falls_back_to_subprocess_when_gpu_disabled_or_mps_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, capture_output=True, text=True, check=False):
        calls.append(cmd)
        out_idx = cmd.index("-p") + 1
        with open(cmd[out_idx], "w", encoding="utf-8") as fh:
            fh.write(">s1\nMALLL\nSSS..\n")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(tmbed_mod, "_mps_available", lambda: False)
    monkeypatch.setattr(tmbed_mod, "_cuda_available", lambda: False)

    b_cpu = TMbedBackend(use_gpu=False)
    r_cpu = b_cpu.predict({"s1": "MALLL"})
    assert r_cpu["s1"].has_sp
    assert "--no-use-gpu" in calls[-1]

    b_no_mps = TMbedBackend(use_gpu=True)
    r_no_mps = b_no_mps.predict({"s1": "MALLL"})
    assert r_no_mps["s1"].has_sp
    assert "--no-use-gpu" not in calls[-1]


def test_tmbed_mps_oom_splits_batch_and_falls_back_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_calls: list[str] = []
    sync_calls: list[str] = []
    cpu_calls: list[list[str]] = []
    mps_attempts: list[list[str]] = []

    fake_mps = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: sync_calls.append("sync"),
        empty_cache=lambda: empty_calls.append("empty"),
    )
    monkeypatch.setattr(tmbed_mod, "_mps_available", lambda: True)
    monkeypatch.setattr(torch.backends, "mps", fake_mps, raising=False)
    monkeypatch.setattr(torch, "mps", fake_mps, raising=False)
    orig_device = torch.device
    monkeypatch.setattr(torch, "device", lambda name: orig_device("cpu") if name == "mps" else orig_device(name))

    backend = TMbedBackend(use_gpu=True, batch_size=4096, empty_cache_every=16)
    backend._mps_initialized = True
    backend._tok = object()
    backend._enc = object()
    backend._decoder = object()

    def fake_run_batch(batch, device, aa_map, pred_map):
        ids = [p.header for p in batch]
        mps_attempts.append(ids)
        if len(batch) > 1 or batch[0].header == "giant":
            raise RuntimeError("MPS command buffer execution failed: Insufficient Memory")
        return {p.header: tmbed_mod.parse_3line_topology(p.header, "SSS..", backend="tmbed_mps") for p in batch}

    def fake_cli(sequences, force_cpu: bool = False):
        assert force_cpu is True
        cpu_calls.append(sorted(sequences.keys()))
        return {sid: tmbed_mod.parse_3line_topology(sid, "SSS..", backend="tmbed") for sid in sequences}

    monkeypatch.setattr(backend, "_run_mps_batch", fake_run_batch)
    monkeypatch.setattr(backend, "_predict_cli", fake_cli)

    res = backend.predict({"ok": "M" * 5, "giant": "A" * 5})
    assert set(res.keys()) == {"ok", "giant"}
    assert res["ok"].backend == "tmbed_mps"
    assert res["giant"].backend == "tmbed"
    assert cpu_calls == [["giant"]]
    assert len(empty_calls) >= 2
    assert len(sync_calls) >= 2


def test_tmbed_gpu_progress_logging(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: None,
        empty_cache=lambda: None,
    )
    monkeypatch.setattr(tmbed_mod, "_mps_available", lambda: False)
    monkeypatch.setattr(tmbed_mod, "_cuda_available", lambda: True)
    monkeypatch.setattr(torch, "cuda", fake_cuda, raising=False)
    orig_device = torch.device
    monkeypatch.setattr(torch, "device", lambda name: orig_device("cpu") if name == "cuda" else orig_device(name))

    backend = TMbedBackend(use_gpu=True, batch_size=10, progress=True)
    backend._mps_initialized = True
    backend._gpu_device_type = "cuda"
    backend._tok = object()
    backend._enc = object()
    backend._decoder = object()

    def fake_run_batch(batch, device, aa_map, pred_map, backend_label="tmbed_mps"):
        return {
            p.header: tmbed_mod.parse_3line_topology(p.header, "SSS..", backend=backend_label)
            for p in batch
        }

    monkeypatch.setattr(backend, "_run_mps_batch", fake_run_batch)
    backend.predict({"p1": "M" * 5, "p2": "A" * 5, "p3": "L" * 5})
    out = capsys.readouterr().out
    assert "TMbed [cuda]: 3 / 3 (100.0%)" in out


def test_tmbed_cuda_in_process_and_oom_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_calls: list[str] = []
    sync_calls: list[str] = []
    cpu_calls: list[list[str]] = []

    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: sync_calls.append("sync"),
        empty_cache=lambda: empty_calls.append("empty"),
    )
    monkeypatch.setattr(tmbed_mod, "_mps_available", lambda: False)
    monkeypatch.setattr(tmbed_mod, "_cuda_available", lambda: True)
    monkeypatch.setattr(torch, "cuda", fake_cuda, raising=False)
    orig_device = torch.device
    monkeypatch.setattr(torch, "device", lambda name: orig_device("cpu") if name == "cuda" else orig_device(name))

    backend = TMbedBackend(use_gpu=True, batch_size=4096, empty_cache_every=16)
    backend._mps_initialized = True
    backend._gpu_device_type = "cuda"
    backend._tok = object()
    backend._enc = object()
    backend._decoder = object()

    def fake_run_batch(batch, device, aa_map, pred_map, backend_label="tmbed_mps"):
        if len(batch) > 1 or batch[0].header == "giant":
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return {
            p.header: tmbed_mod.parse_3line_topology(p.header, "SSS..", backend=backend_label)
            for p in batch
        }

    def fake_cli(sequences, force_cpu: bool = False):
        assert force_cpu is True
        cpu_calls.append(sorted(sequences.keys()))
        return {sid: tmbed_mod.parse_3line_topology(sid, "SSS..", backend="tmbed") for sid in sequences}

    monkeypatch.setattr(backend, "_run_mps_batch", fake_run_batch)
    monkeypatch.setattr(backend, "_predict_cli", fake_cli)

    res = backend.predict({"ok": "M" * 5, "giant": "A" * 5})
    assert set(res.keys()) == {"ok", "giant"}
    assert res["ok"].backend == "tmbed_cuda"
    assert res["giant"].backend == "tmbed"
    assert cpu_calls == [["giant"]]
    assert len(empty_calls) >= 2
    assert len(sync_calls) >= 2


def test_tmbed_gpu_progress_logging(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        synchronize=lambda: None,
        empty_cache=lambda: None,
    )
    monkeypatch.setattr(tmbed_mod, "_mps_available", lambda: False)
    monkeypatch.setattr(tmbed_mod, "_cuda_available", lambda: True)
    monkeypatch.setattr(torch, "cuda", fake_cuda, raising=False)
    orig_device = torch.device
    monkeypatch.setattr(torch, "device", lambda name: orig_device("cpu") if name == "cuda" else orig_device(name))

    backend = TMbedBackend(use_gpu=True, batch_size=10, progress=True)
    backend._mps_initialized = True
    backend._gpu_device_type = "cuda"
    backend._tok = object()
    backend._enc = object()
    backend._decoder = object()

    def fake_run_batch(batch, device, aa_map, pred_map, backend_label="tmbed_mps"):
        return {
            p.header: tmbed_mod.parse_3line_topology(p.header, "SSS..", backend=backend_label)
            for p in batch
        }

    monkeypatch.setattr(backend, "_run_mps_batch", fake_run_batch)
    backend.predict({"p1": "M" * 5, "p2": "A" * 5, "p3": "L" * 5})
    out = capsys.readouterr().out
    assert "TMbed [cuda]: 3 / 3 (100.0%)" in out
