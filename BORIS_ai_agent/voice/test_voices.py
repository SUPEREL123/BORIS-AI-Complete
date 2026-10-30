#!/usr/bin/env python3
"""Test different neural voices to find the warmest one."""
import asyncio
import edge_tts

TEXT = "Welcome to Boris AI Agent, the next generation of animal detection."

VOICES = [
    "en-US-AriaNeural",
    "en-US-JennyNeural",
    "en-US-MichelleNeural",
    "en-US-SaraNeural",
    "en-US-DavisNeural",
    "en-US-TonyNeural",
    "en-US-NancyNeural",
    "en-US-AnaNeural",
]

async def main():
    for v in VOICES:
        try:
            comm = edge_tts.Communicate(TEXT, v, rate="+0%", pitch="+0Hz")
            out = f"test_{v.replace('-', '_').replace('Neural','')}.mp3"
            await comm.save(out)
            print(f"OK  {v} -> {out}")
        except Exception as e:
            print(f"ERR {v}: {e}")

asyncio.run(main())
