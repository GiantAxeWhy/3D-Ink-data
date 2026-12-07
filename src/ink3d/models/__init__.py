"""3D volumetric models for Vesuvius Challenge 3D Ink Detection."""

from ink3d.models.dinovol_unet3d import DinovolInkConfig, DinovolInkUNet3D
from ink3d.models.resunet3d import InkSurfaceResUNet3D, ModelConfig

__all__ = [
    "DinovolInkConfig",
    "DinovolInkUNet3D",
    "InkSurfaceResUNet3D",
    "ModelConfig",
]
