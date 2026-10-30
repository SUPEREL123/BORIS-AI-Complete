#!/usr/bin/env python3
"""Test Aria with different voice settings (SSML) to find the warmest one."""
import asyncio
import edge_tts

TEXT = "Welcome to Boris AI Agent, the next generation of animal detection. Let me show you how easy it is to detect any animal in your wildlife video."

def ssml(text, voice, rate, pitch, volume):
    return (
        f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">'
        f'<voice name="{voice}">'
        f'<prosody rate="{rate}" pitch="{pitch}" volume="{volume}">'
        f'{text}'
        f'</prosody></voice></speak>'
    )

SETTINGS = [
    ("Aria_normal",      "en-US-AriaNeural",      "+0%",  "+0Hz",   "+0%"),
    ("Aria_warm_slow",   "en-US-AriaNeural",      "-8%",  "-2Hz",   "+5%"),
    ("Aria_warm_v2",     "en-US-AriaNeural",      "-12%", "-3Hz",   "+8%"),
    ("Aria_friendly",    "en-US-AriaNeural",      "-5%",  "-1Hz",   "+3%"),
    ("Jenny_warm",       "en-US-JennyNeural",     "-10%", "-2Hz",   "+5%"),
    ("Michelle_warm",    "en-US-MichelleNeural",  "-10%", "-2Hz",   "+5%"),
    ("Ana_warm",         "en-US-AnaNeural",       "-10%", "-2Hz",   "+5%"),
    ("Aria_fast",        "en-US-AriaNeural",      "+5%",  "+0Hz",   "+0%"),
]

async def main():
    for name, voice, rate, pitch, volume in SETTINGS:
        try:
            xml = ssml(TEXT, voice, rate, pitch, volume)
            comm = edge_tts.Communicate(xml, voice)
            out = f"test_{name}.mp3"
            await comm.save(out)
            print(f"OK  {name}: rate={rate} pitch={pitch} vol={volume}")
        except Exception as e:
            print(f"ERR {name}: {e}")

asyncio.run(main())
