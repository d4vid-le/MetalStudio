#!/usr/bin/env python3
"""Generate the MetalStudio app icon (dev tool). Run inside the reference pixi env (needs PIL + numpy).

Draws a deep-space rounded square with a glowing amber "gaussian splat" cluster.
"""
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "App", "MetalStudio", "Assets.xcassets", "AppIcon.appiconset")
os.makedirs(OUT, exist_ok=True)

S = 1024
INSET = 100
R = 230
W = S - 2 * INSET


def radial(size, cx, cy, radius, color, power=2.0):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
    a = np.clip(1 - d, 0, 1) ** power
    img = np.zeros((size, size, 4), dtype=np.float32)
    img[..., 0], img[..., 1], img[..., 2] = color
    img[..., 3] = a * 255
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGBA")


# 1. Background rounded square (vertical gradient deep navy -> charcoal) with soft top glow
bg = np.zeros((S, S, 4), dtype=np.float32)
yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
t = np.clip((yy - INSET) / W, 0, 1)
top = np.array([20, 24, 40], dtype=np.float32)
bot = np.array([8, 9, 15], dtype=np.float32)
for c in range(3):
    bg[..., c] = top[c] * (1 - t) + bot[c] * t
bg[..., 3] = 255
bg_img = Image.fromarray(bg.astype(np.uint8), "RGBA")

mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([INSET, INSET, S - INSET, S - INSET], radius=R, fill=255)

canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))
canvas.paste(bg_img, (0, 0), mask)

# subtle inner rim highlight
rim = Image.new("RGBA", (S, S), (0, 0, 0, 0))
rd = ImageDraw.Draw(rim)
rd.rounded_rectangle([INSET + 4, INSET + 4, S - INSET - 4, S - INSET - 4], radius=R - 4,
                     outline=(255, 255, 255, 38), width=6)
canvas = Image.alpha_composite(canvas, rim)

# 2. Glow halos behind the cluster
cx, cy = S / 2, S / 2 + 10
glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
glow = Image.alpha_composite(glow, radial(S, cx - 30, cy - 20, 330, (255, 122, 48), 2.2))
glow = Image.alpha_composite(glow, radial(S, cx + 60, cy + 70, 250, (96, 120, 255), 2.4))
glow = glow.filter(ImageFilter.GaussianBlur(38))
canvas = Image.alpha_composite(canvas, Image.composite(glow, Image.new("RGBA", (S, S), (0, 0, 0, 0)), mask))

# 3. The "splat": a bright core sphere rendered as a dense cluster of soft dots + orbiting splats
rng = random.Random(1214)
splat = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(splat)
RAD = 168
for i in range(2600):
    # uniform point on sphere
    while True:
        u, v, w = rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)
        if u * u + v * v + w * w <= 1:
            break
    n = math.sqrt(u * u + v * v + w * w)
    u, v, w = u / n, v / n, w / n
    x = cx + u * RAD
    y = cy - v * RAD
    # lighting from top-left
    lam = max(0.0, 0.55 * (-u) + 0.6 * (-v) + 0.58 * w)
    # color ramp: deep orange shadow -> amber -> warm cream highlight
    r = int(120 + 135 * lam)
    g = int(48 + 128 * lam)
    b = int(22 + 150 * lam ** 2.2)
    size = 2.2 + 3.0 * lam
    alpha = int(70 + 150 * lam)
    d.ellipse([x - size, y - size, x + size, y + size], fill=(min(255, r), min(255, g), min(255, b), alpha))
# soft bloom over the sphere
bloom = splat.filter(ImageFilter.GaussianBlur(6))
canvas = Image.alpha_composite(canvas, Image.composite(bloom, Image.new("RGBA", (S, S), (0, 0, 0, 0)), mask))
canvas = Image.alpha_composite(canvas, Image.composite(splat, Image.new("RGBA", (S, S), (0, 0, 0, 0)), mask))

# 4. A few floating splats around the sphere (gaussian feel)
dots = Image.new("RGBA", (S, S), (0, 0, 0, 0))
dd = ImageDraw.Draw(dots)
for _ in range(46):
    ang = rng.uniform(0, 2 * math.pi)
    dist = rng.uniform(RAD + 24, RAD + 130)
    x = cx + math.cos(ang) * dist
    y = cy + math.sin(ang) * dist * 0.92
    sz = rng.uniform(3, 12)
    if math.sin(ang) > 0.2:
        col = (255, 168, 92)
    else:
        col = (140, 165, 255)
    dd.ellipse([x - sz, y - sz, x + sz, y + sz], fill=col + (int(rng.uniform(70, 190)),))
dots = dots.filter(ImageFilter.GaussianBlur(1.6))
canvas = Image.alpha_composite(canvas, Image.composite(dots, Image.new("RGBA", (S, S), (0, 0, 0, 0)), mask))

canvas.save(os.path.join(OUT, "icon_1024.png"))

sizes = [16, 32, 64, 128, 256, 512, 1024]
for s in sizes:
    canvas.resize((s, s), Image.LANCZOS).save(os.path.join(OUT, f"icon_{s}.png"))

images = []
for s in [16, 32, 128, 256, 512]:
    images.append({"idiom": "mac", "scale": "1x", "size": f"{s}x{s}", "filename": f"icon_{s}.png"})
    images.append({"idiom": "mac", "scale": "2x", "size": f"{s}x{s}", "filename": f"icon_{min(1024, s * 2)}.png"})
import json
with open(os.path.join(OUT, "Contents.json"), "w") as f:
    json.dump({"images": images, "info": {"author": "xcode", "version": 1}}, f, indent=2)
print("wrote icon set to", OUT)
