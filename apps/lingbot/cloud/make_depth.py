#!/usr/bin/env python3
"""Relative depth for each demo scene, for the page's 3D steering view (not used by the model).

    .venv/bin/python apps/lingbot/cloud/make_depth.py apps/lingbot/cloud/scenes

Writes ``<scene>/depth.png``: 8-bit inverse depth (near = white), 320 px wide, from Depth Anything V2
Small (Apache-2.0). The page displaces a grid by it, so it only needs to be smooth and roughly right.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import pipeline


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("scenes"))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    estimate = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=device)
    for scene in sorted(p for p in root.iterdir() if (p / "image.jpg").is_file()):
        image = Image.open(scene / "image.jpg").convert("RGB")
        disparity = np.asarray(estimate(image)["predicted_depth"].squeeze().float().cpu(), dtype=np.float32)
        low, high = np.percentile(disparity, (1, 99.5))
        normalized = np.clip((disparity - low) / max(high - low, 1e-6), 0, 1)
        width = 320
        height = round(width * image.height / image.width)
        Image.fromarray((normalized * 255).round().astype(np.uint8)).resize((width, height), Image.BICUBIC).save(
            scene / "depth.png", optimize=True)
        print(scene.name, f"{(scene / 'depth.png').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
