"""Download the public NHANES August 2021-August 2023 files used in the analysis."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{table}.xpt"

TABLES = [
    "DEMO_L",
    "BMX_L",
    "LUX_L",
    "HDL_L",
    "TRIGLY_L",
    "TCHOL_L",
    "GHB_L",
    "GLU_L",
    "INS_L",
    "BIOPRO_L",
    "CBC_L",
    "FERTIN_L",
    "BPXO_L",
    "HEPBD_L",
    "HEPC_L",
    "ALQ_L",
    "DIQ_L",
    "BPQ_L",
    "FASTQX_L",
    "RXQ_RX_L",
    "HSCRP_L",
    "ALB_CR_L",
]

# SHA-256 of the files used for the published analysis (where recorded at the time).
# CDC occasionally reposts files; a mismatch is reported but does not stop the run.
REFERENCE_SHA256 = {
    "DEMO_L": "ca4374a158b493b8b0163e1388da21d57a18d1b9cecff2aa4e2fa2bec494fe23",
    "BMX_L": "44440c416d9ad709e8b1708a5975378ab4d5b18edc39eb5015c2ae7186500170",
    "LUX_L": "40e49c5f1b58054e4787cd59cdeb224cd7658784b760274c3449bd4c1eb64c34",
    "HDL_L": "c1bb43df5ca366f470b411c043f4aee7ae6552a7f4bca1178bc87b24fb9a7300",
    "TRIGLY_L": "77679864c33b98d9b6db528f3a0ac0a15ea34bde9731c04d23bc9801277975f4",
    "GHB_L": "67aee0353160e2392dc0a33bece99b90764a630c76d82415ac4639105ad9dd03",
    "GLU_L": "70f773ab37e3d8485341f32137e280e05b9279e5fe9b6f0362e4052d8fe9a201",
    "INS_L": "cdbf53b644805e5e67725c81ee32048dad3c06687689435b042a7a144cb9ec65",
    "BIOPRO_L": "912b345aad6b71d53a3bc299a7f3bb0d5530e9fa5b6e76d2d00103979861a476",
    "CBC_L": "4405da2a5899dcd11e3ef4dbec0b4d2fca6d736a3efa7a85afee668baa95923f",
    "DIQ_L": "9535a023673ae869afae19d842d8679e06f6a464606ac15900686b41ef05090f",
    "HSCRP_L": "c56098d7c33509087a4645dfdf39936c14213d9123e1e718831a10d5bc4e3a1b",
    "ALB_CR_L": "fc011a80d14419884559372a3196f0a268b494f4f2fa972d00be1f3a23ba3c41",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fetch(url: str, dest: Path, attempts: int = 3) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "masld-clusters-reproduction"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
            if not data.startswith(b"HEADER RECORD"):
                raise ValueError(f"{url} did not return a SAS transport file")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)


def download(raw_dir: Path | str = "data/raw", verbose: bool = True) -> dict:
    """Fetch missing XPT files into ``raw_dir`` and write ``manifest.json`` with SHA-256 sums."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for table in TABLES:
        dest = raw_dir / f"{table}.xpt"
        url = BASE_URL.format(table=table)
        status = "present"
        if not dest.exists():
            if verbose:
                print(f"downloading {table}", flush=True)
            _fetch(url, dest)
            status = "downloaded"
        digest = sha256(dest)
        reference = REFERENCE_SHA256.get(table)
        manifest[table] = {
            "url": url,
            "file": dest.name,
            "bytes": dest.stat().st_size,
            "sha256": digest,
            "matches_published_analysis": None if reference is None else digest == reference,
            "status": status,
        }
        if reference is not None and digest != reference and verbose:
            print(f"warning: {table}.xpt differs from the file used for the paper", flush=True)
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
