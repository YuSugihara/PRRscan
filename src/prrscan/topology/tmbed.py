"""TMbed membrane topology backend (OSS Apache-2.0, CPU/MPS/CUDA)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from prrscan.io import write_fasta
from prrscan.models import TopologyResult
from prrscan.topology.base import TopologyBackend, register_backend
from prrscan.topology.external import parse_3line_file, parse_3line_topology


def _mps_available() -> bool:
    """Return True when PyTorch Apple MPS backend is available."""
    try:
        import torch

        return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        return False


def _cuda_available() -> bool:
    """Return True when PyTorch CUDA backend is available."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _sync_and_empty_cache(device_type: str) -> None:
    """Synchronize GPU device and release cached allocator memory."""
    import torch

    if device_type == "cuda" and hasattr(torch, "cuda"):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    elif device_type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
        torch.mps.empty_cache()


def _configure_tf_quiet_env() -> None:
    """Prevent transformers from probing CPU-only TensorFlow (avoids noisy CUDA stub logs)."""
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


class TMbedBackend(TopologyBackend):
    """Runs TMbed via native Apple MPS / CUDA (when enabled/available) or `python -m tmbed`."""

    name = "tmbed"

    def __init__(
        self,
        use_gpu: bool = False,
        batch_size: int = 4096,
        num_threads: int | None = None,
        out_format: int = 4,
        model_dir: Path | str | None = None,
        empty_cache_every: int = 16,
        progress: bool = False,
    ) -> None:
        self.use_gpu = use_gpu
        self.batch_size = batch_size
        self.num_threads = num_threads
        self.out_format = out_format
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.empty_cache_every = empty_cache_every
        self.progress = progress
        self._mps_initialized = False
        self._gpu_device_type: str | None = None
        self._tok = None
        self._enc = None
        self._cnn_models: list = []
        self._decoder = None

    def _init_gpu_if_needed(self, device_type: str) -> None:
        if self._mps_initialized and self._gpu_device_type in (None, device_type):
            return
        _configure_tf_quiet_env()
        import tmbed
        import torch
        from tmbed.model import Predictor
        from tmbed.viterbi import Decoder
        from transformers import T5EncoderModel, T5Tokenizer

        device = torch.device(device_type)
        hf_model_id = "Rostlab/prot_t5_xl_half_uniref50-enc"
        default_local_dir = Path("models/tmbed_t5")
        save_to_cache: Path | None = None
        if self.model_dir is not None:
            if (self.model_dir / "config.json").is_file():
                encoder_source: Path | str = self.model_dir
            else:
                encoder_source = hf_model_id
                save_to_cache = self.model_dir
        elif (default_local_dir / "config.json").is_file():
            encoder_source = default_local_dir
        else:
            encoder_source = hf_model_id

        t_init = time.perf_counter()
        if self.progress:
            print(
                f"  Loading ProtT5 encoder ({encoder_source}) on {device_type.upper()}...",
                flush=True,
            )

        try:
            tok = T5Tokenizer.from_pretrained(encoder_source, do_lower_case=False, legacy=True)
        except TypeError:
            tok = T5Tokenizer.from_pretrained(encoder_source, do_lower_case=False)

        try:
            enc = T5EncoderModel.from_pretrained(encoder_source, dtype=torch.float16)
        except TypeError:
            enc = T5EncoderModel.from_pretrained(encoder_source, torch_dtype=torch.float16)

        if save_to_cache is not None:
            save_to_cache.mkdir(parents=True, exist_ok=True)
            tok.save_pretrained(save_to_cache)
            enc.save_pretrained(save_to_cache)

        self._tok = tok
        self._enc = enc.eval().requires_grad_(False).to(device)
        cnn_dir = Path(tmbed.__file__).parent / "models" / "cnn"
        self._cnn_models = []
        for model_file in sorted(cnn_dir.glob("*.pt")):
            predictor = Predictor()
            predictor.load_state_dict(torch.load(model_file, map_location="cpu")["model"])
            self._cnn_models.append(predictor.eval().requires_grad_(False).to(device))
        self._decoder = Decoder()
        self._mps_initialized = True
        self._gpu_device_type = device_type
        if self.progress:
            print(
                f"  ProtT5 + 5 TMbed CNNs ready on {device_type.upper()} "
                f"({time.perf_counter() - t_init:.1f}s)",
                flush=True,
            )

    def _init_mps_if_needed(self) -> None:
        self._init_gpu_if_needed("mps")

    def _is_mps_oom(self, exc: BaseException) -> bool:
        import torch

        oom_cls = getattr(torch, "OutOfMemoryError", ())
        if isinstance(exc, oom_cls):
            return True
        msg = str(exc).lower()
        return any(
            pat in msg
            for pat in ("out of memory", "insufficient memory", "command buffer execution failed")
        )

    def _run_mps_batch(
        self,
        batch: list,
        device,
        aa_map: dict[int, str],
        pred_map: dict[int, str],
        backend_label: str = "tmbed_mps",
    ) -> dict[str, TopologyResult]:
        import torch
        from tmbed.utils import make_mask

        assert self._tok is not None and self._enc is not None and self._decoder is not None
        seq_strs = [" ".join(list(p.sequence.upper().translate(aa_map))) for p in batch]
        if hasattr(self._tok, "batch_encode_plus"):
            tokens = self._tok.batch_encode_plus(
                seq_strs, padding="longest", add_special_tokens=True
            )
        else:
            tokens = self._tok(seq_strs, padding="longest", add_special_tokens=True)
        input_ids = torch.tensor(tokens["input_ids"], device=device)
        attention_mask = torch.tensor(tokens["attention_mask"], device=device)
        emb = self._enc(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state.float()
        lengths = [p.length for p in batch]
        mask = make_mask(emb, lengths)
        bsz, seqlen, _ = emb.shape
        probs = torch.zeros((bsz, 5, seqlen), device=device)
        for model in self._cnn_models:
            probs = probs + torch.softmax(model(emb, mask), dim=1)
        probs_cpu = (probs / len(self._cnn_models)).cpu()
        preds = self._decoder(probs_cpu, mask.cpu()).byte()
        batch_results: dict[str, TopologyResult] = {}
        for idx, protein in enumerate(batch):
            topo_str = "".join(pred_map[int(x)] for x in preds[idx, : protein.length])
            batch_results[protein.header] = parse_3line_topology(
                protein.header, topo_str, backend=backend_label
            )
        del input_ids, attention_mask, emb, mask, probs
        return batch_results

    def _predict_gpu(self, sequences: dict[str, str], device_type: str) -> dict[str, TopologyResult]:
        import torch
        from tmbed.utils import Protein, make_batches

        self._init_gpu_if_needed(device_type)
        assert self._tok is not None and self._enc is not None and self._decoder is not None

        device = torch.device(device_type)
        backend_label = f"tmbed_{device_type}"
        aa_map = str.maketrans("BJOUZ", "XXXXX")
        pred_map = {0: "B", 1: "b", 2: "H", 3: "h", 4: "S", 5: "i", 6: "o"}

        proteins = [Protein(sid, seq) for sid, seq in sequences.items()]
        proteins.sort(key=lambda p: p.length)
        effective_batch_size = min(self.batch_size, 2048) if device_type == "cuda" else self.batch_size
        batches = make_batches(proteins, effective_batch_size)

        def _run_batch(batch: list) -> dict[str, TopologyResult]:
            if device_type == "mps":
                return self._run_mps_batch(batch, device, aa_map, pred_map)
            return self._run_mps_batch(
                batch, device, aa_map, pred_map, backend_label=backend_label
            )

        total = len(proteins)
        done = 0
        t0 = time.perf_counter()
        last_t = t0
        last_done = 0
        step_threshold = max(1, total // 10)

        def _report_progress() -> None:
            nonlocal last_t, last_done
            if not self.progress or total == 0:
                return
            now = time.perf_counter()
            if done == total or (done - last_done) >= step_threshold or (now - last_t) >= 10.0:
                elapsed = now - t0
                if done < total:
                    eta = (elapsed / max(1, done)) * (total - done)
                    print(
                        f"  TMbed [{device_type}]: {done:,} / {total:,} "
                        f"({100.0 * done / total:5.1f}%) | elapsed {elapsed:.0f}s | ETA ~{eta:.0f}s",
                        flush=True,
                    )
                else:
                    print(
                        f"  TMbed [{device_type}]: {done:,} / {total:,} (100.0%) | elapsed {elapsed:.1f}s",
                        flush=True,
                    )
                last_t = now
                last_done = done

        results: dict[str, TopologyResult] = {}
        with torch.inference_mode():
            for batch_idx, (a, b) in enumerate(batches, start=1):
                batch = proteins[a:b]
                max_len = max((p.length for p in batch), default=0)
                try:
                    results.update(_run_batch(batch))
                    if max_len >= 1500 or (
                        self.empty_cache_every > 0 and batch_idx % self.empty_cache_every == 0
                    ):
                        _sync_and_empty_cache(device_type)
                except RuntimeError as exc:
                    if not self._is_mps_oom(exc):
                        raise
                    _sync_and_empty_cache(device_type)
                    if len(batch) > 1:
                        for protein in batch:
                            try:
                                results.update(_run_batch([protein]))
                                _sync_and_empty_cache(device_type)
                            except RuntimeError as sub_exc:
                                if not self._is_mps_oom(sub_exc):
                                    raise
                                _sync_and_empty_cache(device_type)
                                if self.progress:
                                    print(
                                        f"  TMbed [{device_type}]: OOM on {protein.header} "
                                        f"({protein.length} aa) -> CPU fallback",
                                        flush=True,
                                    )
                                results.update(
                                    self._predict_cli(
                                        {protein.header: protein.sequence}, force_cpu=True
                                    )
                                )
                    else:
                        if self.progress:
                            print(
                                f"  TMbed [{device_type}]: OOM on {batch[0].header} "
                                f"({batch[0].length} aa) -> CPU fallback",
                                flush=True,
                            )
                        results.update(
                            self._predict_cli(
                                {batch[0].header: batch[0].sequence}, force_cpu=True
                            )
                        )
                done += len(batch)
                _report_progress()

            _sync_and_empty_cache(device_type)

        return {
            seq_id: results.get(seq_id, TopologyResult(seq_id=seq_id, backend="tmbed:missing"))
            for seq_id in sequences
        }

    def _predict_mps(self, sequences: dict[str, str]) -> dict[str, TopologyResult]:
        return self._predict_gpu(sequences, "mps")

    def _predict_cli(
        self, sequences: dict[str, str], force_cpu: bool = False
    ) -> dict[str, TopologyResult]:
        if not sequences:
            return {}
        _configure_tf_quiet_env()
        if self.progress and not force_cpu:
            mode_lbl = "gpu" if self.use_gpu else "cpu"
            print(
                f"  TMbed [cli/{mode_lbl}]: predicting {len(sequences):,} proteins...",
                flush=True,
            )
        with tempfile.TemporaryDirectory(prefix="prrscan_tmbed_") as tmpdir:
            tmp_path = Path(tmpdir)
            fasta_path = tmp_path / "input.fasta"
            out_path = tmp_path / "output.3line"
            write_fasta(sequences, fasta_path)

            cmd = [
                sys.executable,
                "-m",
                "tmbed",
                "predict",
                "-f",
                str(fasta_path),
                "-p",
                str(out_path),
                "--out-format",
                str(self.out_format),
                "--batch-size",
                str(self.batch_size),
            ]
            if force_cpu or not self.use_gpu:
                cmd.append("--no-use-gpu")
            if self.num_threads is not None:
                cmd.extend(["--threads", str(self.num_threads)])
            if self.model_dir is not None:
                cmd.extend(["--model-dir", str(self.model_dir)])

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"TMbed prediction failed (exit {proc.returncode}): {proc.stderr.strip()}"
                )

            parsed = parse_3line_file(out_path, backend="tmbed")

        return {
            seq_id: parsed.get(seq_id, TopologyResult(seq_id=seq_id, backend="tmbed:missing"))
            for seq_id in sequences
        }

    def predict(self, sequences: dict[str, str]) -> dict[str, TopologyResult]:
        if not sequences:
            return {}
        if self.use_gpu and _mps_available():
            return self._predict_mps(sequences)
        if self.use_gpu and _cuda_available():
            return self._predict_gpu(sequences, "cuda")
        return self._predict_cli(sequences, force_cpu=False)


register_backend("tmbed", TMbedBackend)
