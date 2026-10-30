#!/bin/bash
# Generate voice lines using macOS 'say' with Samantha voice
# Then post-process with ffmpeg for warmth, normalization

cd "$(dirname "$0")"

VOICE="Samantha"
RATE="175"

LINES=(
  "intro|Welcome to Boris A I Agent, the next generation of animal detection."
  "upload|Step one. Drop any wildlife video into the browser."
  "loaded|Stream loaded. Preparing for analysis."
  "species|Step two. Just type the species to detect."
  "prompt|Y O L O E understands any animal. No training needed."
  "execute|Step three. One click to launch the neural network."
  "running|Y O L O E 26 L is now processing every frame."
  "progress|Each frame is analyzed and masked with pixel perfect accuracy."
  "complete|Segmentation complete. Four hundred and eighty seven frames detected."
  "confidence|Average confidence, zero point nine one."
  "output|Here is the segmented output. The lion, on every frame."
  "universal|The same pipeline works for any species. Pandas, elephants, dolphins."
  "next|Let's try another one. This time, a panda."
  "panda_loaded|Stream loaded."
  "panda_run|Running Y O L O E on the panda footage."
  "panda_done|Done. One hundred and seventy two frames detected."
  "panda_output|Same workflow. Different species. Perfect results."
  "tagline|Zero training. Universal detection."
  "brand|Boris A I Agent. Open source computer vision."
  "end|Try it today."
)

for line in "${LINES[@]}"; do
  IFS='|' read -r key text <<< "$line"
  echo "Generating: $key"
  say -v "$VOICE" -r "$RATE" -o "${key}.aiff" "$text"
  ffmpeg -y -i "${key}.aiff" \
    -af "highpass=f=80,lowpass=f=12000,bass=g=2,treble=g=1.5,acompressor=threshold=-18dB:ratio=3:attack=20:release=200,loudnorm=I=-18:TP=-1.5:LRA=11" \
    -ar 22050 -ac 1 -b:a 64k \
    "${key}.mp3" 2>/dev/null
  rm -f "${key}.aiff"
done

echo ""
echo "Generated files:"
ls -la *.mp3
