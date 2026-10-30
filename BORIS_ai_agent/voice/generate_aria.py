#!/usr/bin/env python3
"""
Generate warm, natural voice lines using Microsoft Edge TTS (neural voices).
Uses Michelle (en-US-MichelleNeural) with warm SSML settings.
"""
import asyncio
import edge_tts
from pathlib import Path
import sys

VOICE = "en-US-MichelleNeural"
RATE  = "+15%"   # faster — Michelle's natural pace is too slow
PITCH = "-2Hz"   # slightly lower for warmth
VOLUME = "+5%"

# Voice lines synced to the visual timeline
LINES = {
    "intro":         "Welcome to Boris A I Agent, the next generation of animal detection.",
    "upload":        "Step one. Drop any wildlife video into the browser.",
    "loaded":        "Stream loaded. Preparing for analysis.",
    "species":       "Step two. Just type the species to detect.",
    "prompt":        "Y O L O E understands any animal. No training needed.",
    "execute":       "Step three. One click to launch the neural network.",
    "running":       "Y O L O E 26 L is now processing every frame.",
    "progress":      "Each frame is analyzed and masked with pixel perfect accuracy.",
    "complete":      "Segmentation complete. Four hundred and eighty seven frames detected.",
    "confidence":    "Average confidence, zero point nine one.",
    "output":        "Here is the segmented output. The lion, on every frame.",
    "universal":     "The same pipeline works for any species. Pandas, elephants, dolphins.",
    "next":          "Let's try another one. This time, a panda.",
    "panda_loaded":  "Stream loaded.",
    "panda_run":     "Running Y O L O E on the panda footage.",
    "panda_done":    "Done. One hundred and seventy two frames detected.",
    "panda_output":  "Same workflow. Different species. Perfect results.",
    "tagline":       "Zero training. Universal detection.",
    "brand":         "Boris A I Agent. Open source computer vision.",
    "end":           "Try it today.",
}

def ssml(text, voice, rate, pitch, volume):
    return (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">'
        f'<voice name="{voice}">'
        f'<prosody rate="{rate}" pitch="{pitch}" volume="{volume}">'
        f'{text}'
        f'</prosody></voice></speak>'
    )

async def main():
    out_dir = Path(__file__).resolve().parent
    for name, text in LINES.items():
        try:
            xml = ssml(text, VOICE, RATE, PITCH, VOLUME)
            comm = edge_tts.Communicate(xml, VOICE)
            out_path = out_dir / f"{name}.mp3"
            await comm.save(str(out_path))
            size = out_path.stat().st_size
            print(f"OK  {name:18} {size:>6} bytes  -  {text[:60]}")
        except Exception as e:
            print(f"ERR {name}: {e}", file=sys.stderr)

asyncio.run(main())
