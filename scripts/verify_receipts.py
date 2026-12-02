#!/usr/bin/env python3
# This software, "guided_alphafold", © 2026, ETH Zurich, created by Advaith Maddipatla,
# Nadav Bojan Sellam, Meital Bojan, Volodymyr Masalitin, Sanketh Vedula, Paul Schanda,
# Ailie Marx, Alexander M. Bronstein, is licensed under the ETH Non-Commercial
# No-Distribution Licence (the "Licence"); you may not use this software except in
# compliance with the Licence. You may obtain a copy of the Licence text at:
# https://transfer.ethz.ch/researchers/noncommercial/ncnd-license.html

"""Verify a chained run-receipt manifest (recompute event + chain digests)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.run_receipts import verify_manifest


def main() -> int:
    p = argparse.ArgumentParser(description="Verify SHA-256 run-receipt manifest")
    p.add_argument("manifest", type=str, help="Path to *_receipt_manifest.json")
    args = p.parse_args()
    summary = verify_manifest(args.manifest)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("VERIFY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
