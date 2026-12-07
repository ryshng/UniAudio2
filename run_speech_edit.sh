set -e

#cambiar segun el dataset
DATASET="ravdess"
DATASET_DIR="/mnt/datasets/RAVDESS/NEUTRAL"
AUGMENTED_DEST="RAVDESSAugmented"

DATASET="emomatchsp"
DATASET_DIR="/mnt/datasets/EmoMatchSpanishDB"
AUGMENTED_DEST="EmoMatchSpanishDBAugmented"

# rutas estaticas
DATA_ROOT="/var/tmp_home/shuanglong/uniaudio2-data"
OUTPUT_DIR="/var/tmp_home/shuanglong/output"

mkdir -p "$OUTPUT_DIR"

docker run --rm --gpus all --network none \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e USER="$(id -un)" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  --mount "type=bind,src=$DATA_ROOT/checkpoints,dst=/models,readonly" \
  --mount "type=bind,src=$DATA_ROOT/config,dst=/config,readonly" \
  --mount "type=bind,src=$DATASET_DIR,dst=/audios,readonly" \
  --mount "type=bind,src=$OUTPUT_DIR,dst=/output" \
  uniaudio2:dev python speech_edit_inference.py \
    --stage all \
    --dataset "$DATASET" \
    --audio_dir /audios \
    --output_dir "/output/$AUGMENTED_DEST" \
    --prompt_text "Edit the speech according to the following instruction:" \
    --llm_train_config /models/llm_config.yaml \
    --resume /models/llm_ep3.checkpoint \
    --exp_dir /output \
    --text_tokenizer_path /app/tools/tokenizer/Text2ID/llama3_2_tokenizer \
    --audio_tokenizer_config /config/infer_config.yaml \
    --audio_model_path /models/llm_ep3.checkpoint \
    --codec_config /config/infer_config.yaml \
    --codec_ckpt /models/ReasoningCodec.checkpoint \
    --codec_steps 10
