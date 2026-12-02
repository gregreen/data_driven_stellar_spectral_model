"""Wait for the AIP XP service to come back, then take the whole sample.

The ESA Gaia Archive serves DR4 ``MEAN_SPECTRUM_XP`` only through DataLink, at
roughly **30 s per spectrum** (measured: 43 s for one, 143 s for five, 300 s
timeout for twenty), so 16 384 stars are about 137 hours there.  The Gaia@AIP
data delivery service returns the same product for many stars at once -- the
pilot run fetched 20 spectra in ~10 s -- but it was down for maintenance all
evening ("The page is currently down for maintenance").

So this watcher polls the AIP capabilities endpoint every ``--interval`` seconds
and, the moment it answers, downloads the full sample with 1000-id blocks,
attaches the DR3 ids from the cached mapping, stops the archive shards and merges
everything into ``data/raw/gaia_xp/xp_sample_16384.h5``.

    nohup python scripts/aip_watchdog.py > /tmp/aip_watchdog.log 2>&1 &

It gives up after ``--hours`` hours and leaves the shard files in place.
"""

from __future__ import annotations

import argparse
import glob
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
XP_DIR = ROOT / "data" / "raw" / "gaia_xp"
MAP_PATH = XP_DIR / "xp_sample_16384_map.npz"
AIP_OUT = XP_DIR / "xp_sample_16384_aip.h5"
MERGED = XP_DIR / "xp_sample_16384.h5"


def aip_is_up(token: str, *, timeout: float = 60.0) -> bool:
    """True when the AIP TAP endpoint answers with a VOSI document."""
    try:
        response = requests.get(
            "https://gaia.aip.de/tap/capabilities",
            headers={"Authorization": f"Token {token}"},
            timeout=timeout,
        )
    except Exception:  # noqa: BLE001 - any failure means "not yet"
        return False
    return response.status_code == 200 and b"capabilities" in response.content


def attach_dr3_ids(path: Path, map_path: Path) -> None:
    """Add ``dr3_source_id`` to a file downloaded with DR4 ids only."""
    from ssm import io as ssm_io

    with np.load(map_path) as mapping:
        lookup = dict(zip(mapping["source_id"].tolist(), mapping["dr3_source_id"].tolist()))
    data = ssm_io.read_h5(path)
    data.pop("__attrs__", None)
    if "dr3_source_id" in data:
        return
    data["dr3_source_id"] = np.asarray(
        [lookup.get(int(s), -1) for s in data["source_id"]], dtype=np.int64
    )
    ssm_io.write_h5(path, data, attrs={"dr3_mapped": True})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=600.0, help="seconds between probes")
    parser.add_argument("--hours", type=float, default=13.0, help="give up after this long")
    args = parser.parse_args()

    deadline = time.time() + 3600.0 * args.hours
    print(f"watching AIP for {args.hours:.1f} h, probing every {args.interval:.0f} s", flush=True)

    from ssm.gaia_xp import load_token

    token = load_token()
    while time.time() < deadline:
        if aip_is_up(token):
            print(f"{time.strftime('%H:%M:%S')} AIP is up; starting the download", flush=True)
            command = [
                str(ROOT / ".venv" / "bin" / "ssm"), "download-xp",
                "--ids-file", str(XP_DIR / "xp_sample_16384_ids.npy"),
                "--source", "aip", "--block-size", "1000",
                "--out", str(AIP_OUT),
            ]
            result = subprocess.run(command, cwd=ROOT)
            if result.returncode == 0 and AIP_OUT.exists():
                print("AIP download finished; stopping the archive shards", flush=True)
                subprocess.run(["pkill", "-f", "ssm download-xp"])
                if MAP_PATH.exists():
                    attach_dr3_ids(AIP_OUT, MAP_PATH)
                shards = sorted(glob.glob(str(XP_DIR / "xp_sample_*_shard*.h5")))
                everything = [str(AIP_OUT), *[s for s in shards if Path(s).stat().st_size > 0]]
                from ssm.gaia_xp import merge_xp_files

                merge_xp_files([Path(p) for p in everything], MERGED, force=True)
                print(f"merged into {MERGED}", flush=True)
                return 0
            print("AIP download failed; back to waiting", flush=True)
        else:
            print(f"{time.strftime('%H:%M:%S')} AIP still down", flush=True)
        time.sleep(args.interval)

    print("gave up; shard files are left in place", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
