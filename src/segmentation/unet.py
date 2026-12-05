# =============================================================================
# src/segmentation/unet.py
#
# Purpose:
#   Genuine PyTorch U-Net architecture and crack mask quantification helpers
#   for Phase 3 pixel-level segmentation.
#
# Status:
#   Architecture and pixel-measurement utilities ready.
#   No trained U-Net checkpoint exists yet — segmentation stays marked
#   "Not Operational (Pending Trained U-Net Weights)" in the UI until trained
#   on a verified pixel-annotated crack mask dataset.
# =============================================================================

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn


DEFAULT_UNET_CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "unet_crack_best.pth"


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CrackUNet(nn.Module):
    """Standard 4-level encoder-decoder U-Net for binary crack mask segmentation."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, features: tuple[int, ...] = (64, 128, 256, 512)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        ch = in_channels
        for feat in features:
            self.downs.append(DoubleConv(ch, feat))
            ch = feat

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for feat in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feat * 2, feat))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip = skips[idx // 2]
            if x.shape != skip.shape:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat((skip, x), dim=1)
            x = self.ups[idx + 1](x)

        return self.final_conv(x)


def is_segmentation_available(checkpoint_path: Path = DEFAULT_UNET_CHECKPOINT) -> bool:
    """Return True only when a genuine trained U-Net checkpoint file exists."""
    return checkpoint_path.is_file() and checkpoint_path.stat().st_size > 0


def quantify_crack_mask(
    binary_mask: np.ndarray,
    mm_per_pixel: float | None = None,
) -> dict[str, Any]:
    """
    Compute pixel-level crack measurements from a binary segmentation mask (0/1 or 0/255).
    Physical mm/mm^2 values are ONLY calculated if a valid calibration factor
    (`mm_per_pixel > 0`) is explicitly supplied.
    """
    mask = (binary_mask > 0).astype(np.uint8)
    total_pixels = int(mask.size)
    crack_pixels = int(mask.sum())
    area_ratio = float(crack_pixels / total_pixels) if total_pixels > 0 else 0.0

    # Distance transform gives local half-width along medial skeleton pixels
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if crack_pixels > 0:
        # Thin morphological skeleton via OpenCV iterative erosion fallback (no extra deps required)
        skel = np.zeros_like(mask)
        temp = mask.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        while True:
            eroded = cv2.erode(temp, kernel)
            opened = cv2.dilate(eroded, kernel)
            diff = cv2.subtract(temp, opened)
            skel = cv2.bitwise_or(skel, diff)
            temp = eroded
            if cv2.countNonZero(temp) == 0:
                break
        skel_pixels = int(np.count_nonzero(skel))
        widths_px = dist[skel > 0] * 2.0
        avg_width_px = float(np.mean(widths_px)) if widths_px.size > 0 else 0.0
        max_width_px = float(np.max(widths_px)) if widths_px.size > 0 else 0.0
        length_px = float(skel_pixels)
    else:
        length_px = 0.0
        avg_width_px = 0.0
        max_width_px = 0.0

    metrics: dict[str, Any] = {
        "calibrated": bool(mm_per_pixel is not None and mm_per_pixel > 0),
        "crack_pixel_area": crack_pixels,
        "total_pixels": total_pixels,
        "crack_area_ratio_percent": round(area_ratio * 100.0, 4),
        "crack_length_px": round(length_px, 2),
        "avg_crack_width_px": round(avg_width_px, 2),
        "max_crack_width_px": round(max_width_px, 2),
    }
    if mm_per_pixel is not None and mm_per_pixel > 0:
        metrics.update({
            "mm_per_pixel": float(mm_per_pixel),
            "crack_length_mm": round(length_px * mm_per_pixel, 2),
            "avg_crack_width_mm": round(avg_width_px * mm_per_pixel, 2),
            "max_crack_width_mm": round(max_width_px * mm_per_pixel, 2),
            "crack_area_mm2": round(crack_pixels * (mm_per_pixel ** 2), 2),
        })
    return metrics
