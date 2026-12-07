"""Vendored pure-PyTorch DINOVOL 3D backbone modules (adapted from ScrollPrize/villa/dinovol)."""

from ink3d.dinovol.loader import (
    DEFAULT_DINOVOL_FILE,
    DEFAULT_DINOVOL_REPO,
    LoadedDinovolBackbone,
    load_dinovol_backbone,
    normalize_crop_for_dinovol,
)

__all__ = [
    "DEFAULT_DINOVOL_FILE",
    "DEFAULT_DINOVOL_REPO",
    "LoadedDinovolBackbone",
    "load_dinovol_backbone",
    "normalize_crop_for_dinovol",
]
