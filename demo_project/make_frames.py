"""Generate annotated frames for the BORIS demo penguin video."""
from PIL import Image, ImageDraw, ImageFont
import os

W, H, FPS, DURATION = 640, 360, 25, 60
TOTAL = FPS * DURATION

SEGMENTS = [
    (0,  15, "FORAGE",   (50, 205, 50)),
    (15, 30, "REST",     (255, 165, 0)),
    (30, 45, "FORAGE",   (50, 205, 50)),
    (45, 55, "VOCALIZE", (220, 20, 60)),
    (55, 60, "REST",     (255, 165, 0)),
]

os.makedirs("frames", exist_ok=True)
title_font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 24)
big_font   = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 56)

for i in range(TOTAL):
    t = i / FPS
    img = Image.new("RGB", (W, H), (30, 96, 145))
    d = ImageDraw.Draw(img)
    d.text((20, 20), "Penguin Demo Video (60s)", fill="white", font=title_font)
    d.text((W - 160, 20), f"{t:0.1f}s", fill="yellow", font=title_font)
    for s_start, s_end, label, color in SEGMENTS:
        if s_start <= t < s_end:
            d.rectangle([(40, 280), (W - 40, 340)], outline=color, width=3)
            d.text((60, 295), label, fill=color, font=big_font)
            break
    img.save(f"frames/f{i:04d}.png")

print(f"frames written: {TOTAL}")
