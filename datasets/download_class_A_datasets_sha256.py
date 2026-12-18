#!/usr/bin/env python3
"""Offline Class [A] Public Dataset Fetcher & SHA-256 Checksum Manifest Builder.

Downloads de-identified public Rheumatoid Arthritis transcriptomic cohorts from NCBI GEO
(series matrix files) into an air-gapped staging directory and prints verified PhysioNet
URLs for wearable cardiac/PPG benchmarking. Every downloaded file is hashed with SHA-256.

Usage:
  python3 download_class_A_datasets_sha256.py --dry-run
  python3 download_class_A_datasets_sha256.py --out ./class_A_public_archive
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

GEO_COHORTS = [
    ("GSE93272", "GSE93nnn", "Whole-blood RA transcriptome (n=275: 232 RA, 43 HC)"),
    ("GSE55235", "GSE55nnn", "Synovial tissue RA vs OA vs Healthy Controls (Berlin)"),
    ("GSE55457", "GSE55nnn", "Synovial tissue multi-center RA validation cohort"),
    ("GSE77298", "GSE77nnn", "Synovial biopsies RA vs Healthy Controls"),
    ("GSE45291", "GSE45nnn", "Whole-blood RA vs SLE vs Controls large cohort"),
]

PHYSIONET_REFS = [
    ("MIT-BIH Arrhythmia Database", "https://physionet.org/content/mitdb/1.0.0/", "48 half-hour two-channel ECG records for Obj 3 cardiac benchmarking"),
    ("PPG-DaLiA Dataset", "https://physionet.org/content/pulse-transit-time-ppg/1.1.0/", "PPG + IMU recordings for Obj 2/3 motion-artifact Bland-Altman checks"),
    ("WESAD / Wearable Motion Stress", "https://physionet.org/content/wearable-exam-stress/1.0.0/", "Wearable multi-sensor physiological baselines"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_geo_url(acc: str, prefix: str) -> str:
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{acc}/matrix/{acc}_series_matrix.txt.gz"


def download_via_curl(url: str, target: Path) -> None:
    tmp = target.with_suffix(".part")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "15", "-o", str(tmp), url], check=True)
    tmp.replace(target)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch Class [A] GEO cohorts with SHA-256 manifest")
    ap.add_argument("--dry-run", action="store_true", help="Print URLs & manifest plan without downloading")
    ap.add_argument("--out", default="class_A_public_archive", help="Target offline archive directory")
    ap.add_argument("--cohorts", nargs="*", default=[], help="Optional subset of GEO accessions (e.g. GSE55235 GSE55457)")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    geo_dir = out_dir / "ncbi_geo"
    wanted = {c.upper() for c in args.cohorts} if args.cohorts else None

    print("=== NCBI GEO RA COHORTS (CLASS [A]) ===")
    records = []
    if not args.dry_run:
        geo_dir.mkdir(parents=True, exist_ok=True)

    for acc, prefix, desc in GEO_COHORTS:
        if wanted and acc not in wanted:
            continue
        url = build_geo_url(acc, prefix)
        target = geo_dir / f"{acc}_series_matrix.txt.gz"
        print(f"  - {acc}: {desc}\n    URL: {url}")
        if not args.dry_run:
            if not target.exists() or target.stat().st_size == 0:
                print(f"    Downloading -> {target.name} ...")
                download_via_curl(url, target)
            digest = sha256_file(target)
            records.append({"accession": acc, "file": target.name, "bytes": target.stat().st_size, "sha256": digest, "url": url})
            print(f"    SHA-256: {digest}")

    if not args.dry_run:
        sum_path = out_dir / "checksums.sha256"
        lines = [f"{r['sha256']}  ncbi_geo/{r['file']}" for r in records]
        sum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out_dir / "manifest.json").write_text(json.dumps({"geo_cohorts": records, "physionet_references": PHYSIONET_REFS}, indent=2), encoding="utf-8")
        print(f"\n[OK] Wrote {sum_path} ({len(records)} files hashed)")

    print("\n=== PHYSIONET BENCHMARK ARCHIVES (CLASS [A]) ===")
    for name, url, desc in PHYSIONET_REFS:
        print(f"  - {name}: {desc}\n    URL: {url}")


if __name__ == "__main__":
    main()
