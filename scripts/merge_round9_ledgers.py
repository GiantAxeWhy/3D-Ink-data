"""Merge base Round 9 V9 Clean shards + Stage 3 ATLAS-15k shards into one symlinked audited dataset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from ink3d.compliance import audit_ledger_file


def merge_round9_datasets(
    *,
    base_shards_dir: Path,
    base_ledger: Path,
    atlas_shards_dir: Path,
    atlas_ledger: Path,
    out_shards_dir: Path,
    out_ledger: Path,
    include_atlas_val: bool = False,
) -> dict[str, Any]:
    out_shards_dir.mkdir(parents=True, exist_ok=True)
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    counts: dict[str, int] = {"base": 0, "atlas": 0}

    def _add(src_dir: Path, ledger_path: Path, tag: str, skip_val: bool = False) -> None:
        raw = json.loads(ledger_path.read_text(encoding="utf-8"))
        for r in raw.get("regions", []):
            cid = str(r.get("cube_id", ""))
            if not cid or cid in seen:
                continue
            if skip_val and (r.get("split") == "val" or str(r.get("domain", "")).startswith("val_")):
                continue
            src = (src_dir / f"{cid}.npz").resolve()
            if not src.exists():
                continue
            dst = out_shards_dir / f"{cid}.npz"
            if not dst.exists() and not dst.is_symlink():
                os.symlink(src, dst)
            seen.add(cid)
            merged.append(r)
            counts[tag] += 1

    _add(base_shards_dir, base_ledger, "base", skip_val=False)
    _add(atlas_shards_dir, atlas_ledger, "atlas", skip_val=not include_atlas_val)

    out_ledger.parent.mkdir(parents=True, exist_ok=True)
    out_ledger.write_text(json.dumps({"regions": merged}, indent=2) + "\n", encoding="utf-8")
    n_audited, violations = audit_ledger_file(out_ledger)
    if violations:
        raise RuntimeError(f"Merged ledger compliance audit FAILED: {violations[:3]}")
    summary = {"total": n_audited, "base": counts["base"], "atlas": counts["atlas"], "violations": 0}
    print(f"Merged dataset verified: {summary}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge V9 Clean + Stage 3 ATLAS-15k shards & ledgers")
    ap.add_argument("--base-shards-dir", type=Path, required=True)
    ap.add_argument("--base-ledger", type=Path, required=True)
    ap.add_argument("--atlas-shards-dir", type=Path, required=True)
    ap.add_argument("--atlas-ledger", type=Path, required=True)
    ap.add_argument("--out-shards-dir", type=Path, required=True)
    ap.add_argument("--out-ledger", type=Path, required=True)
    ap.add_argument("--include-atlas-val", action="store_true")
    args = ap.parse_args()
    merge_round9_datasets(
        base_shards_dir=args.base_shards_dir,
        base_ledger=args.base_ledger,
        atlas_shards_dir=args.atlas_shards_dir,
        atlas_ledger=args.atlas_ledger,
        out_shards_dir=args.out_shards_dir,
        out_ledger=args.out_ledger,
        include_atlas_val=bool(args.include_atlas_val),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
