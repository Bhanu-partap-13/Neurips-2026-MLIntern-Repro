#!/usr/bin/env python3
"""Validate the pilot environment (read-only).

Checks:
  - Python >= 3.12.
  - Released Light checkpoints exist on the RecursiveMAS org (configs/models.json
    -> released_checkpoints).
  - MATH500 (HuggingFaceH4/MATH-500, default split "test") and MBPP+
    (evalplus/mbppplus, split "test") exist; their revisions match the
    manifests written by pilot10_hf run --dry-run.
  - Writes configs/environment.json with versions/revisions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG / "RecursiveMAS"))


def main() -> int:
    from huggingface_hub import HfApi
    import importlib.metadata as md

    api = HfApi()
    ok = True
    env: dict = {}

    print("== environment ==")
    py = sys.version.split()[0]
    print(f"  python={py} (>=3.12 required)")
    ok &= tuple(int(x) for x in py.split(".")[:2]) >= (3, 12)
    env["python_version"] = py
    for pkg in ("torch", "transformers", "datasets", "huggingface-hub", "openai"):
        try:
            ver = md.version(pkg)
            print(f"  {pkg}={ver}")
            env[pkg] = ver
        except Exception:
            print(f"  {pkg}: MISSING")
            env[pkg] = None

    print("== models (RecursiveMAS org) ==")
    models_cfg = json.loads((PKG / "configs" / "models.json").read_text(encoding="utf-8"))
    for key, repo_id in models_cfg.get("released_checkpoints", {}).items():
        try:
            info = api.repo_info(repo_id, repo_type="model")
            print(f"  {key}: {repo_id} OK (sha={info.sha[:12]}…)")
            env[f"model::{key}"] = {"repo_id": repo_id, "sha": info.sha}
        except Exception as exc:  # noqa: BLE001
            print(f"  {key}: {repo_id} MISSING/ERROR: {exc}")
            ok = False

    print("== datasets ==")
    for repo_id in ("HuggingFaceH4/MATH-500", "evalplus/mbppplus"):
        try:
            info = api.repo_info(repo_id, repo_type="dataset")
            print(f"  {repo_id} OK (sha={info.sha[:12]}…)")
            env[f"dataset::{repo_id}"] = info.sha
        except Exception as exc:  # noqa: BLE001
            print(f"  {repo_id} MISSING/ERROR: {exc}")
            ok = False

    # cross-check dataset revisions vs pilot manifests
    print("== manifest/dataset revision match ==")
    for name in ("math500_pilot10_seed0.json", "mbppplus_pilot10_seed0.json"):
        path = PKG / "manifests" / name
        if not path.exists():
            print(f"  {name}: missing (run pilot --dry-run first)")
            ok = False
            continue
        man = json.loads(path.read_text(encoding="utf-8"))
        hub = env.get("dataset::HuggingFaceH4/MATH-500") if name.startswith("math500") else env.get("dataset::evalplus/mbppplus")
        match = bool(hub) and hub.startswith(man["revision"][:12])
        print(f"  {name}: revision={man['revision'][:12]}… hub={str(hub)[:12] if hub else None} match={match}")
        ok &= match

    (PKG / "configs" / "environment.json").write_text(json.dumps(env, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nwritten configs/environment.json; VALIDATION {'PASSED' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
