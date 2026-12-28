#!/usr/bin/env python3
"""Restore the AimBuddy model binaries stored in this folder.

The GitHub upload route used for this handover accepts text only, so every
binary model file is stored here as a base64 text file (`*.b64`). This script
decodes each one back to its original bytes under `restored/`, and verifies
size + SHA-256 against `manifest.json`. Plain-text files listed in the
manifest (NCNN `.param`, profiles, score files) are copied unchanged.

Usage:
    python3 restore_models.py

Exit code 0 means every file restored and verified. No network needed.
"""
import base64
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    manifest = json.loads((HERE / "manifest.json").read_text())
    out_root = HERE / "restored"
    ok = True
    for entry in manifest["files"]:
        src = HERE / entry["path"]
        raw = src.read_bytes()
        data = base64.b64decode(raw) if entry["encoding"] == "base64" else raw
        digest = hashlib.sha256(data).hexdigest()
        good = digest == entry["sha256"] and len(data) == entry["size"]
        ok = ok and good
        dst = out_root / entry["output"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        print(f"{'OK      ' if good else 'MISMATCH'}  {entry['output']}  "
              f"({len(data)} B, sha256 {digest[:16]}...)")
    print("\nAll files restored and verified." if ok
          else "\nSOME FILES FAILED VERIFICATION - do not use them.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
