"""Fail-closed competition compliance checks for the Vesuvius Challenge 3D Ink Detection Prize.

Enforces two hard prize rules:
1. Physical crop bound: every 3D input crop must be <= 2.5 mm on each side.
2. Zero reserved-region leakage: no training, fine-tuning, self-supervised pretraining,
   distillation, or pseudo-labeling region may overlap the highest-z third of any of the
   13 listed 2027 Grand Prize 8-9 um scroll volumes (or sibling scans covering them).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

MAX_CROP_PHYSICAL_UM = 2500.0  # 2.5 mm


class ComplianceError(ValueError):
    """Raised when a crop size or training region violates 3D Ink Detection Prize rules."""


@dataclass(frozen=True)
class ReservedVolumeRule:
    scroll_id: str
    volume_id: str
    policy: str  # "reserve_top_third" or "reserve_entire_sibling_scan"
    pixel_size_um: float
    shape_zyx: tuple[int, int, int]
    z_reserved_min: int
    z_reserved_max_exclusive: int


@dataclass(frozen=True)
class TrainingRegion:
    scroll_id: str
    volume_id: str
    z0: int
    z1: int
    y0: int
    y1: int
    x0: int
    x1: int
    pixel_size_um: float | None = None
    source: str = ""

    def validate_bounds(self) -> None:
        if not (0 <= self.z0 < self.z1 and 0 <= self.y0 < self.y1 and 0 <= self.x0 < self.x1):
            raise ComplianceError(
                f"Invalid bounding box for {self.scroll_id}/{self.volume_id}: "
                f"z=[{self.z0},{self.z1}), y=[{self.y0},{self.y1}), x=[{self.x0},{self.x1})"
            )


def default_reserved_manifest_path() -> Path:
    return Path(__file__).resolve().parents[2] / "manifests" / "reserved_regions.json"


def load_reserved_rules(manifest_path: Path | None = None) -> tuple[set[str], dict[tuple[str, str], ReservedVolumeRule]]:
    path = manifest_path or default_reserved_manifest_path()
    if not path.exists():
        raise ComplianceError(f"Reserved regions manifest missing (fail-closed): {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    reserved_scrolls = set(data.get("reserved_scroll_ids", []))
    rules: dict[tuple[str, str], ReservedVolumeRule] = {}

    for entry in data.get("volumes", []):
        shape = entry.get("shape_zyx")
        z_min = entry.get("z_reserved_min")
        z_max = entry.get("z_reserved_max_exclusive")
        if not shape or z_min is None or z_max is None:
            raise ComplianceError(
                f"Incomplete reserved region metadata for {entry.get('scroll_id')}/{entry.get('volume_id')}"
            )
        rule = ReservedVolumeRule(
            scroll_id=entry["scroll_id"],
            volume_id=entry["volume_id"],
            policy=entry["policy"],
            pixel_size_um=float(entry["pixel_size_um"]),
            shape_zyx=(int(shape[0]), int(shape[1]), int(shape[2])),
            z_reserved_min=int(z_min),
            z_reserved_max_exclusive=int(z_max),
        )
        rules[(rule.scroll_id, rule.volume_id)] = rule
        reserved_scrolls.add(rule.scroll_id)

    if len(reserved_scrolls) < 13:
        raise ComplianceError(
            f"Expected at least 13 Grand Prize reserved scrolls, found {len(reserved_scrolls)}"
        )
    return reserved_scrolls, rules


def validate_crop_physical_size(
    crop_shape_zyx: tuple[int, int, int],
    pixel_size_um: float,
    max_physical_um: float = MAX_CROP_PHYSICAL_UM,
) -> dict[str, float]:
    """Verify every axis of a 3D input crop is <= 2.5 mm."""
    if pixel_size_um <= 0:
        raise ComplianceError(f"pixel_size_um must be positive, got {pixel_size_um}")
    if len(crop_shape_zyx) != 3 or any(d <= 0 for d in crop_shape_zyx):
        raise ComplianceError(f"crop_shape_zyx must be 3 positive integers, got {crop_shape_zyx}")

    extents_um = tuple(d * pixel_size_um for d in crop_shape_zyx)
    max_extent_um = max(extents_um)
    if max_extent_um > max_physical_um + 1e-6:
        raise ComplianceError(
            f"Crop {crop_shape_zyx} at {pixel_size_um:.3f} um/voxel spans "
            f"{max_extent_um / 1000.0:.4f} mm, exceeding the 2.5 mm ({max_physical_um} um) limit!"
        )
    return {
        "z_mm": extents_um[0] / 1000.0,
        "y_mm": extents_um[1] / 1000.0,
        "x_mm": extents_um[2] / 1000.0,
        "max_mm": max_extent_um / 1000.0,
    }


def validate_training_region(
    region: TrainingRegion,
    manifest_path: Path | None = None,
    *,
    allow_gp_bottom_two_thirds: bool = False,
    safety_margin_voxels: int = 128,
) -> None:
    """Fail-closed check ensuring a training box cannot overlap any reserved region.

    By default (`allow_gp_bottom_two_thirds=False`), ANY region from the 13 Grand Prize
    scrolls is rejected outright for airtight zero-leakage safety. When explicitly enabled,
    only strictly verified regions below `z_reserved_min - safety_margin_voxels` on the
    listed primary 8-9 um volume are permitted (sibling scans at other resolutions remain blocked).
    """
    region.validate_bounds()
    reserved_scrolls, rules = load_reserved_rules(manifest_path)

    if region.scroll_id not in reserved_scrolls:
        return

    if not allow_gp_bottom_two_thirds:
        raise ComplianceError(
            f"Blocked Grand Prize scroll {region.scroll_id}/{region.volume_id} "
            f"(z=[{region.z0},{region.z1})). Training on GP scrolls is disabled by default "
            f"to guarantee zero reserved-region leakage."
        )

    rule = rules.get((region.scroll_id, region.volume_id))
    if rule is None:
        raise ComplianceError(
            f"Unknown volume {region.volume_id} on reserved scroll {region.scroll_id} — "
            f"fail-closed block because physical overlap with top-third cannot be ruled out."
        )

    if rule.policy != "reserve_top_third":
        raise ComplianceError(
            f"Volume {region.scroll_id}/{region.volume_id} has policy={rule.policy!r}; "
            f"entire sibling scan is blocked to prevent physical overlap with reserved top-third."
        )

    safe_z_limit = rule.z_reserved_min - max(0, safety_margin_voxels)
    if region.z1 > safe_z_limit:
        raise ComplianceError(
            f"Reserved top-third violation on {region.scroll_id}/{region.volume_id}: "
            f"region z=[{region.z0},{region.z1}) crosses safe limit z<={safe_z_limit} "
            f"(reserved top-third starts at z={rule.z_reserved_min} of {rule.shape_zyx[0]})."
        )


def audit_regions(
    regions: Iterable[TrainingRegion],
    manifest_path: Path | None = None,
    *,
    allow_gp_bottom_two_thirds: bool = False,
    safety_margin_voxels: int = 128,
) -> list[str]:
    """Validate an iterable of regions; return a list of violation messages (empty == pass)."""
    violations: list[str] = []
    for idx, region in enumerate(regions):
        try:
            validate_training_region(
                region,
                manifest_path=manifest_path,
                allow_gp_bottom_two_thirds=allow_gp_bottom_two_thirds,
                safety_margin_voxels=safety_margin_voxels,
            )
            if region.pixel_size_um is not None:
                validate_crop_physical_size(
                    (region.z1 - region.z0, region.y1 - region.y0, region.x1 - region.x0),
                    region.pixel_size_um,
                )
        except ComplianceError as exc:
            violations.append(f"Region #{idx} ({region.scroll_id}/{region.volume_id}): {exc}")
    return violations


def audit_ledger_file(
    ledger_path: Path,
    manifest_path: Path | None = None,
    *,
    allow_gp_bottom_two_thirds: bool = False,
) -> tuple[int, list[str]]:
    data = json.loads(ledger_path.read_text(encoding="utf-8"))
    raw_regions = data.get("regions", [])
    parsed: list[TrainingRegion] = []
    for item in raw_regions:
        parsed.append(
            TrainingRegion(
                scroll_id=str(item["scroll_id"]),
                volume_id=str(item["volume_id"]),
                z0=int(item["z0"]),
                z1=int(item["z1"]),
                y0=int(item["y0"]),
                y1=int(item["y1"]),
                x0=int(item["x0"]),
                x1=int(item["x1"]),
                pixel_size_um=float(item["pixel_size_um"]) if item.get("pixel_size_um") is not None else None,
                source=str(item.get("source", "")),
            )
        )
    violations = audit_regions(
        parsed,
        manifest_path=manifest_path,
        allow_gp_bottom_two_thirds=allow_gp_bottom_two_thirds,
    )
    return len(parsed), violations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit 3D Ink Detection training coordinate ledger for rule compliance")
    ap.add_argument(
        "--ledger",
        type=Path,
        default=Path("manifests/training_regions_used.json"),
        help="Path to training_regions_used.json",
    )
    ap.add_argument(
        "--reserved-manifest",
        type=Path,
        default=None,
        help="Optional override path to reserved_regions.json",
    )
    ap.add_argument(
        "--allow-gp-bottom-two-thirds",
        action="store_true",
        help="Allow bottom 2/3 of primary GP volumes (still enforces strict z margin)",
    )
    args = ap.parse_args(argv)

    count, violations = audit_ledger_file(
        args.ledger,
        manifest_path=args.reserved_manifest,
        allow_gp_bottom_two_thirds=args.allow_gp_bottom_two_thirds,
    )
    if violations:
        print(f"FAIL: {len(violations)} compliance violation(s) found across {count} region(s):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print(f"PASS: Audited {count} training region(s) — 0 reserved-region or crop-size violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
