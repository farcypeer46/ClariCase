"""Pack Blender turntable frames into web assets.

For each team folder of f00.png .. fNN.png (RGBA, straight alpha) this writes:
  <team>.lg.webp   6x6 sheet of large frames (desktop hero / focused view)
  <team>.md.webp   6x6 sheet of medium frames (the hero on phones)
  <team>.sm.webp   6x6 sheet of small frames (fan and atlas ring)
  <team>.icon.webp one centred frame for the interface
Resampling happens in premultiplied space so glass edges keep no dark fringe.

  python3 pack_assets.py RAW_DIR OUT_DIR [--lg 640 --md 320 --sm 160 --icon 192]
"""

import argparse
import json
import os

from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("raw")
parser.add_argument("out")
parser.add_argument("--lg", type=int, default=640)
parser.add_argument("--md", type=int, default=320)
parser.add_argument("--sm", type=int, default=160)
parser.add_argument("--icon", type=int, default=192)
parser.add_argument("--cols", type=int, default=6)
parser.add_argument("--quality", type=int, default=90)
args = parser.parse_args()


def load(path):
    image = Image.open(path)
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    return image


def resize(image, size):
    if image.width == size:
        return image
    return image.convert("RGBa").resize((size, size), Image.LANCZOS).convert("RGBA")


def sheet(frames, size, cols):
    rows = -(-len(frames) // cols)
    out = Image.new("RGBA", (cols * size, rows * size), (0, 0, 0, 0))
    for i, frame in enumerate(frames):
        out.paste(resize(frame, size), ((i % cols) * size, (i // cols) * size))
    return out


def save(image, path, quality):
    image.save(path, "WEBP", quality=quality, alpha_quality=100, method=6)
    return os.path.getsize(path)


os.makedirs(args.out, exist_ok=True)
manifest = {"cols": args.cols, "lg": args.lg, "md": args.md, "sm": args.sm, "teams": {}}
# Packing only some teams (say after `--only T03` renders) keeps the others.
manifest_path = os.path.join(args.out, "manifest.json")
if os.path.exists(manifest_path):
    with open(manifest_path) as handle:
        manifest["teams"].update(json.load(handle).get("teams", {}))
for team in sorted(os.listdir(args.raw)):
    folder = os.path.join(args.raw, team)
    if not os.path.isdir(folder):
        continue
    names = sorted(n for n in os.listdir(folder) if n.endswith(".png"))
    if not names:
        continue
    frames = [load(os.path.join(folder, n)) for n in names]
    lg = save(sheet(frames, args.lg, args.cols), os.path.join(args.out, f"{team}.lg.webp"), args.quality)
    md = save(sheet(frames, args.md, args.cols), os.path.join(args.out, f"{team}.md.webp"), args.quality)
    sm = save(sheet(frames, args.sm, args.cols), os.path.join(args.out, f"{team}.sm.webp"), args.quality)
    icon = save(resize(frames[len(frames) // 2], args.icon), os.path.join(args.out, f"{team}.icon.webp"), 92)
    manifest["teams"][team] = {"frames": len(frames)}
    print(f"{team}: {len(frames)} frames  lg {lg // 1024} KB  md {md // 1024} KB  sm {sm // 1024} KB  icon {icon // 1024} KB")
with open(os.path.join(args.out, "manifest.json"), "w") as handle:
    json.dump(manifest, handle, indent=1)
