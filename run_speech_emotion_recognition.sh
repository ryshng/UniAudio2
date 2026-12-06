#!/usr/bin/env bash
set -e

# cambiar segun el dataset
AUGMENTED_DEST="RAVDESSAugmented"
DATASET="ravdess"
OUTPUT_NAME="ravdess-augmented.csv"


MODEL_DIR="/var/tmp_home/shuanglong/models/wav2vecEmoMatchDB"
AUDIO_DIR="/var/tmp_home/shuanglong/output/$AUGMENTED_DEST"
OUTPUT_DIR="/var/tmp_home/shuanglong/predictions"


mkdir -p "$OUTPUT_DIR"

docker run --rm --gpus all --network none \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e USER="$(id -un)" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  --mount "type=bind,src=$AUDIO_DIR,dst=/audios,readonly" \
  --mount "type=bind,src=$OUTPUT_DIR,dst=/app/speech_emotion_recognition/output" \
  ser-inference python -m speech_emotion_recognition.main \
    --model_path /model \
    --audio_dir /audios \
    --dataset "$DATASET" \
    --output "$OUTPUT_NAME"
