set -e

DATA_ROOT="/var/tmp_home/shuanglong/uniaudio2-data"
DATASET_DIR="/mnt/datasets/RAVDESS/NEUTRAL"
OUTPUT_DIR="/var/tmp_home/shuanglong/output"

mkdir -p "$OUTPUT_DIR"

docker run --rm --gpus all --network none \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e USER="$(id -un)" \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  --mount "type=bind,src=$DATA_ROOT/checkpoints,dst=/models,readonly" \
  --mount "type=bind,src=$DATA_ROOT/config,dst=/config,readonly" \
  --mount "type=bind,src=$DATASET_DIR,dst=/app/datasets/RAVDESS,readonly" \
  --mount "type=bind,src=$OUTPUT_DIR,dst=/output" \
  uniaudio2:dev python speech_edit_inference.py \
    --stage all \
    --dataset ravdess \
    --audio_dir /app/datasets/RAVDESS \
    --output_dir /output/RAVDESSGenerated \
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
