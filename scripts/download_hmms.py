"""Download and SHA256-verify the MIT-licensed iTAK Plant_Pkinase_fam.hmm database."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ITAK_DB_URL = "https://github.com/kentnf/iTAK/releases/download/db-v1/itak-db-v1.tar.gz"
ITAK_DB_SHA256 = "ca1a2c3057290fddef4769fa1a4dfeef7318a3d1b65eaf17e170495ddca10dd4"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_itak_hmms(out_dir: Path, keep_tarball: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target_hmm = out_dir / "Plant_Pkinase_fam.hmm"
    if target_hmm.is_file():
        print(f"Already present: {target_hmm}")
        return target_hmm

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        tar_path = out_dir / "itak-db-v1.tar.gz" if keep_tarball else tmp_dir / "itak-db-v1.tar.gz"
        print(f"Downloading {ITAK_DB_URL} -> {tar_path}")
        urllib.request.urlretrieve(ITAK_DB_URL, tar_path)

        digest = sha256_file(tar_path)
        if digest != ITAK_DB_SHA256:
            tar_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA256 mismatch for itak-db-v1.tar.gz: expected {ITAK_DB_SHA256}, got {digest}"
            )
        print(f"Verified SHA256: {digest}")

        with tarfile.open(tar_path, "r:gz") as tf:
            members = [
                m
                for m in tf.getmembers()
                if m.isfile() and not Path(m.name).name.startswith("._") and Path(m.name).name == "Plant_Pkinase_fam.hmm"
            ]
            if not members:
                raise FileNotFoundError("Plant_Pkinase_fam.hmm not found inside itak-db-v1.tar.gz")
            with tf.extractfile(members[0]) as src, target_hmm.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    print(f"Extracted: {target_hmm}")
    return target_hmm


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch iTAK Plant_Pkinase_fam.hmm for PRRscan.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/hmms/itak"),
        help="Destination directory for Plant_Pkinase_fam.hmm (default: data/hmms/itak)",
    )
    parser.add_argument(
        "--keep-tarball",
        action="store_true",
        help="Keep itak-db-v1.tar.gz in --out-dir after extracting Plant_Pkinase_fam.hmm",
    )
    args = parser.parse_args()
    download_itak_hmms(args.out_dir, keep_tarball=args.keep_tarball)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
