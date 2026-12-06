#!/usr/bin/env python
"""Download the Zhang & Kainulainen (2019) VVV PSF photometry catalog.

The catalog (VizieR ``J/A+A/632/A85``) is *not* a normal VizieR table: VizieR
registers only the 348-row ``list`` table.  The photometry itself lives in
``fitstab/<tile>.fit`` (binary FITS) and ``tab/<tile>.dat`` (ASCII), one pair
per VVV tile, and is served only from the CDS FTP tree
``ftp/cats/J/A+A/632/A85/``.

That tree has to be pulled through one of the VizieR mirrors, because port 21
is blocked and CDS proper is offline (Dec 2026 security incident).  Mirrors
serve the same tree under different prefixes, e.g.::

    https://cdsarc.cds.unistra.fr/ftp/cats   (CDS; offline)
    http://vizier.china-vo.org/ftp/cats      (China-VO)
    http://data.bao.ac.cn/vizier/ftp/cats    (China-VO, second host)
    http://vizier.nao.ac.jp/vizier/ftp/cats  (Japan)

Not every mirror carries the bulky ``fitstab/`` directory -- China-VO, for
one, mirrors only ``ReadMe`` and ``list.dat``.  This script therefore probes
each mirror with a 1-byte range request on a real tile before committing to a
multi-hundred-gigabyte download.

Usage::

    # which mirrors can actually serve the FITS tiles?
    python scripts/fetch_vvv_zk.py probe

    # what would be downloaded, and how big is it?
    python scripts/fetch_vvv_zk.py plan

    # download everything (~120 GB), resumable
    python scripts/fetch_vvv_zk.py download --workers 6

    # download only the tiles covering a list of coordinates
    python scripts/fetch_vvv_zk.py download --coords stars.csv

Files land in ``data/raw/vvv_zk/fitstab/<tile>.fit``; a partial download is
written to ``<tile>.fit.part`` and resumed with an HTTP ``Range`` request, so
re-running the command after an interruption is always safe.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import logging
import os
import sys
import time
from pathlib import Path

import requests

CATALOG = "J/A+A/632/A85"

# (name, base URL of the "cats" tree).  Ordered roughly by expected bandwidth
# from Europe/US; the probe picks the first one that can serve FITS tiles.
MIRRORS: tuple[tuple[str, str], ...] = (
    ("cds", "https://cdsarc.cds.unistra.fr/ftp/cats"),
    ("cds-alt", "https://cdsarc.u-strasbg.fr/ftp/cats"),
    ("cfa", "http://vizier.cfa.harvard.edu/ftp/cats"),
    ("china-vo", "http://vizier.china-vo.org/ftp/cats"),
    ("bao", "http://data.bao.ac.cn/vizier/ftp/cats"),
    ("naoj", "http://vizier.nao.ac.jp/vizier/ftp/cats"),
    ("iucaa", "http://vizier.iucaa.in/vizier/ftp/cats"),
    ("hia", "http://vizier.hia.nrc.ca/vizier/ftp/cats"),
    ("idIA", "http://vizier.idia.ac.za/ftp/cats"),
)

DEFAULT_DEST = Path("data/raw/vvv_zk")
# A tile is ~1.6 deg^2; this is the radius used to decide which tiles cover a
# set of coordinates.  Generous, because tile footprints are not circular.
TILE_RADIUS_DEG = 1.2

log = logging.getLogger("fetch_vvv_zk")


# --------------------------------------------------------------------------
# mirror probing
# --------------------------------------------------------------------------
def tile_url(base: str, name: str, subdir: str = "fitstab") -> str:
    return f"{base.rstrip('/')}/{CATALOG}/{subdir}/{name}"


def probe(base: str, timeout: float = 45.0) -> tuple[bool, str]:
    """Return ``(can_serve_fits, reason)`` for one mirror."""
    try:
        r = requests.get(f"{base.rstrip('/')}/{CATALOG}/ReadMe", timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - any network error means "no"
        return False, f"unreachable ({type(exc).__name__})"
    if r.status_code != 200 or "PSF photometric catalog" not in r.text[:400]:
        return False, f"ReadMe HTTP {r.status_code}"

    # ReadMe is mirrored almost everywhere; the tiles are the real test.
    try:
        r = requests.get(
            tile_url(base, "b201.fit"), headers={"Range": "bytes=0-4095"}, timeout=timeout
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"tile unreachable ({type(exc).__name__})"
    if r.status_code not in (200, 206):
        return False, f"fitstab/b201.fit HTTP {r.status_code} (ReadMe OK)"
    if not r.content[8:14].startswith(b"FITS") and b"SIMPLE" not in r.content[:80]:
        return False, "tile response is not FITS"
    return True, "ok"


def pick_mirror(preferred: str | None = None, timeout: float = 45.0) -> tuple[str, str]:
    """First mirror that can serve FITS tiles, as ``(name, base)``."""
    if preferred:
        for name, base in MIRRORS:
            if name == preferred:
                ok, why = probe(base, timeout)
                if not ok:
                    raise SystemExit(f"mirror {name!r} cannot serve tiles: {why}")
                return name, base
        raise SystemExit(f"unknown mirror {preferred!r}; choose from {[n for n, _ in MIRRORS]}")
    for name, base in MIRRORS:
        ok, why = probe(base, timeout)
        log.info("probe %-8s %-42s %s", name, base, why)
        if ok:
            return name, base
    raise SystemExit(
        "no reachable mirror serves the fitstab/ tree; only ReadMe+list.dat are "
        "mirrored right now (CDS is offline).  Re-run when CDS is back."
    )


# --------------------------------------------------------------------------
# tile list
# --------------------------------------------------------------------------
def tile_list(base: str, timeout: float = 90.0) -> list[dict]:
    """Parse the mirrored ``list.dat`` (348 fixed-width rows)."""
    r = requests.get(f"{base.rstrip('/')}/{CATALOG}/list.dat", timeout=timeout)
    r.raise_for_status()
    tiles = []
    for line in r.text.splitlines():
        if len(line) < 57:
            continue
        tiles.append(
            {
                "ra": float(line[0:11]),
                "dec": float(line[12:23]),
                "glon": float(line[24:32]),
                "glat": float(line[33:40]),
                "nrows": int(line[41:48]),
                "fits": line[49:57].strip(),
            }
        )
    if len(tiles) != 348:
        log.warning("expected 348 tiles, parsed %d", len(tiles))
    return tiles


def tiles_covering(tiles: list[dict], ra: list[float], dec: list[float]) -> list[dict]:
    """Tiles whose centre lies within ``TILE_RADIUS_DEG`` of any coordinate."""
    import numpy as np

    ra = np.radians(np.asarray(ra, float))
    dec = np.radians(np.asarray(dec, float))
    keep = []
    for t in tiles:
        sep = np.degrees(
            np.arccos(
                np.clip(
                    np.sin(dec) * np.sin(np.radians(t["dec"]))
                    + np.cos(dec) * np.cos(np.radians(t["dec"]))
                    * np.cos(ra - np.radians(t["ra"])),
                    -1.0,
                    1.0,
                )
            )
        )
        if sep.min() <= TILE_RADIUS_DEG:
            keep.append(t)
    return keep


# --------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------
def _download_one(base: str, dest: Path, tile: dict, retries: int = 4) -> str:
    """Fetch one tile, resuming a ``.part`` file if present."""
    url = tile_url(base, tile["fits"])
    final = dest / "fitstab" / tile["fits"]
    part = final.with_suffix(final.suffix + ".part")
    if final.exists():
        return f"skip {tile['fits']}"
    final.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=120) as r:
                if r.status_code == 416:  # already complete
                    break
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                total = r.headers.get("Content-Length")
                total = int(total) + (have if r.status_code == 206 else 0) if total else None
                mode = "ab" if (have and r.status_code == 206) else "wb"
                with open(part, mode) as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            got = part.stat().st_size
            if total is None or got == total:
                part.replace(final)
                return f"ok   {tile['fits']} ({got / 1e6:.0f} MB)"
            log.warning("%s: short read %d/%d, retrying", tile["fits"], got, total)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s attempt %d/%d failed: %s", tile["fits"], attempt, retries, exc)
            time.sleep(2 * attempt)
    raise RuntimeError(f"giving up on {tile['fits']}")


def download(base: str, dest: Path, tiles: list[dict], workers: int = 6) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    failed = []
    with cf.ThreadPoolExecutor(workers) as ex:
        futures = {ex.submit(_download_one, base, dest, t): t for t in tiles}
        for i, fut in enumerate(cf.as_completed(futures), 1):
            tile = futures[fut]
            try:
                log.info("[%d/%d] %s", i, len(tiles), fut.result())
            except Exception as exc:  # noqa: BLE001
                log.error("[%d/%d] FAILED %s: %s", i, len(tiles), tile["fits"], exc)
                failed.append(tile["fits"])
    if failed:
        raise SystemExit(f"{len(failed)} tiles failed: {' '.join(failed[:10])}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _read_coords(path: Path) -> tuple[list[float], list[float]]:
    ra, dec = [], []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            ra.append(float(row["ra"]))
            dec.append(float(row["dec"]))
    return ra, dec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("probe", "plan", "download"))
    ap.add_argument("--mirror", help="force a mirror by name instead of probing")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--coords", type=Path, help="CSV with ra,dec columns; fetch only covering tiles")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.action == "probe":
        for name, base in MIRRORS:
            ok, why = probe(base)
            print(f"  {'FITS' if ok else '    '}  {name:9s}  {why:44s}  {base}")
        return 0

    name, base = pick_mirror(args.mirror)
    log.info("using mirror %s (%s)", name, base)
    tiles = tile_list(base)
    log.info("%d tiles, %.1f M rows total", len(tiles), sum(t["nrows"] for t in tiles) / 1e6)

    if args.coords:
        ra, dec = _read_coords(args.coords)
        tiles = tiles_covering(tiles, ra, dec)
        log.info("%d tiles cover those %d coordinates", len(tiles), len(ra))

    if args.action == "plan":
        for t in tiles:
            print(f"  {t['fits']:9s}  {t['ra']:8.3f} {t['dec']:8.3f}  "
                  f"l={t['glon']:7.2f} b={t['glat']:6.2f}  {t['nrows']:9,d} rows")
        # 926 M sources over ~29 columns of 2-8 bytes; empirically ~130 B/row.
        print(f"\n  {len(tiles)} tiles, {sum(t['nrows'] for t in tiles) / 1e6:.1f} M sources, "
              f"~{sum(t['nrows'] for t in tiles) * 130 / 1e9:.0f} GB")
        return 0

    download(base, args.dest, tiles, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
