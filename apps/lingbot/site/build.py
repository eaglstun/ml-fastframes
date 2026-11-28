#!/usr/bin/env python3
"""Assemble the GitHub Pages site: static files + the scenes the worker serves.

    python3 apps/lingbot/site/build.py _site            # what .github/workflows/pages.yml publishes
    python3 -m http.server -d _site 8080                # preview; add ?gateway=http://127.0.0.1:3011

Scenes come from apps/lingbot/cloud/scenes, the same directory the worker's --examples-dir reads, so
the page can't offer a scene the GPU doesn't have.
"""
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
SCENES = HERE.parent / "cloud" / "scenes"


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "_site").resolve()
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(HERE, out, ignore=shutil.ignore_patterns("build.py", "__pycache__", ".*"))
    target = out / "scenes"
    target.mkdir()
    scenes = []
    for scene in sorted(p for p in SCENES.iterdir() if (p / "image.jpg").is_file()):
        name = scene.name
        shutil.copy(scene / "image.jpg", target / f"{name}.jpg")
        shutil.copy(scene / "depth.png", target / f"{name}-depth.png")
        with Image.open(scene / "image.jpg") as image:
            image.convert("RGB").resize((640, round(640 * image.height / image.width)), Image.LANCZOS).save(
                target / f"{name}-thumb.jpg", quality=82, optimize=True)
        label = (scene / "label.txt").read_text().strip() if (scene / "label.txt").is_file() else name
        scenes.append({"id": name, "label": label, "image": f"scenes/{name}.jpg", "depth": f"scenes/{name}-depth.png",
                       "thumb": f"scenes/{name}-thumb.jpg"})
    (target / "scenes.json").write_text(json.dumps(scenes, indent=1) + "\n")
    (out / ".nojekyll").write_text("")
    print(f"{out}: {len(scenes)} scenes")


if __name__ == "__main__":
    main()
