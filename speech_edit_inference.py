#!/usr/bin/env python3
"""This script is mainly used for speech edit task."""

import argparse
import glob
import json
import os
import random
from pathlib import Path
import sys
import torch
import torchaudio
import yaml

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from evaluation.speech_edit_ss import Generator
from llm_models.model_new import Model_stage3, ModelArgs
from llm_utils.train_utils import resume_for_inference
from llm_utils.arguments import str2bool
from llm_utils.task_definition import speech_edit_format
from audio_loader import AudioLoader, AudioSample


TASK_NAME="speech_edit"
TASK_PROMPT_SUFFIX = "\n\n"  # match tokenize_tasks: tokenize(p_norm+'\n\n')

def _get_prompt_tensor(args, text_tokenizer):
    """Get prompt tensor from --prompt_text or --prompt_json, tokenized with TASK_PROMPT_SUFFIX."""
    prompt_text = (getattr(args, "prompt_text", None) or "").strip()
    prompt_json_path = getattr(args, "prompt_json", None)
    if prompt_text:
        chosen = prompt_text
    elif prompt_json_path and os.path.isfile(prompt_json_path):
        with open(prompt_json_path, "r", encoding="utf-8") as f:
            prompts_by_task = json.load(f)
        prompt_list = prompts_by_task[TASK_NAME]
        if not prompt_list:
            raise ValueError(f"Task speech_edit has no prompts in {prompt_json_path}.")
        chosen = random.choice(prompt_list)
        print(f"[Prompt] task=speech_edit, chosen: {chosen[:60]}...")
    else:
        raise ValueError("Provide --prompt_text or --prompt_json.")
    text_to_tokenize = chosen.strip() + TASK_PROMPT_SUFFIX
    return torch.tensor(text_tokenizer.tokenize(text_to_tokenize), dtype=torch.long)


def _load_codec(args, device):
    """Load ReasoningCodec_film for encode/decode."""
    from tools.tokenizer.ReasoningCodec_film.reason_tokenizer import ReasoningTokenizer
    music_ssl = getattr(args, "music_ssl_folder", None) or os.path.join(
        _SCRIPT_DIR, "tools", "tokenizer", "ReasoningCodec_film",
        "modules", "our_MERT_BESTRQ", "mert_fairseq"
    )
    if not os.path.isdir(music_ssl):
        music_ssl = os.path.normpath(os.path.join(_SCRIPT_DIR, "tools", "tokenizer", "ReasoningCodec_film", "modules", "our_MERT_BESTRQ", "mert_fairseq"))
    return ReasoningTokenizer(
        train_config=args.codec_config,
        model_path=args.codec_ckpt,
        music_ssl_folder=music_ssl,
        device=device,
    )


def _unload_and_clear_cuda():
    import gc
    torch.cuda.empty_cache()
    gc.collect()


# --------------- Understanding: audio -> tokenize -> LLM -> text ---------------
def _encode_audio_to_tokens(args, device, samples: list[AudioSample]):
    """Encode audio with ReasoningCodec, save *_reason.pt / *_semantic.pt, return (output_dir, list of base names)."""
    codec = _load_codec(args, device)
    sample_rate = codec.sample_rate
    #("audio_001", "/datos/audio_001.wav")
    audio_list = [(sample.source_id, str(sample.audio_path)) for sample in samples]

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)
    names = []
    for name, path in audio_list:
        with torch.no_grad():
            reason_codec, rec_codec = codec.tokenize(path, return_reasoning_text=False)
        # reason_codec, rec_codec: (8, T)
        torch.save(reason_codec.cpu(), os.path.join(out_dir, f"{name}_reason.pt"))
        torch.save(rec_codec.cpu(), os.path.join(out_dir, f"{name}_semantic.pt"))
        names.append(name)
        # wave = codec.detokenize_no_reason(rec_codec, return_reasoning_text=False, steps=10)
        #torchaudio.save(os.path.join(out_dir, f"{name}_wave.wav"), wave, sample_rate=sample_rate)
        print(f"[Encode] {path} -> {name}_reason.pt, {name}_semantic.pt")
    for sample in samples:
        sample.reason_path = Path(out_dir) / f"{sample.source_id}_reason.pt"
        sample.semantic_path = Path(out_dir) / f"{sample.source_id}_semantic.pt"
    return out_dir, names


def _load_config_and_llm(args):
    """Load yaml config and build LLM, restore weights. Return (train_args, model, device)."""
    with open(args.llm_train_config, "r", encoding="utf-8") as f:
        train_args = yaml.safe_load(f)
        train_args = argparse.Namespace(**train_args)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True

    rank = getattr(args, "rank", 0)
    if rank >= 0 and torch.cuda.is_available():
        rank = rank % torch.cuda.device_count()
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device("cpu")

    config = ModelArgs(
        decoder_name=train_args.local_model,
        llm_pretrained_model=train_args.llm_pretrained_model,
        llm_name=train_args.llm_name,
        audio_semantic_vocab_size=train_args.audio_semantic_card,
        audio_reason_vocab_size=train_args.audio_reason_card,
        audio_num_codebooks=train_args.parallel_number - 1,
        audio_embeddings_path=train_args.audio_embeddings_path,
        audio_understanding_expert_path=train_args.audio_understanding_expert_path,
    )
    model = Model_stage3(config)
    model.to(device=device)
    resume_for_inference(args.resume, args.exp_dir, model, device)
    return train_args, model, device

# --------------- Generation: text -> LLM -> token -> Codec decode to wav ---------------
def run_generation_stage1(args, loader: AudioLoader):
    """Generation stage1: load LLM + task Generator from evaluation, predict reason/semantic tokens, save .pt."""
    if loader is None:
        raise TypeError("Empty loader, can't read dataset")
    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    # speech_s2s: input = source audio (or token_dir with source .pt); output = generated .pt
    generated_dir = Path(out_dir) / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    cond_keys = speech_edit_format["keys"][:-2]
    cond_types = speech_edit_format["type"][:-2]

    source_dir = None
    names = []
    if (getattr(args, "audio", None) and os.path.isfile(args.audio)) or (getattr(args, "audio_dir", None) and os.path.isdir(args.audio_dir)):
        device = torch.device(f"cuda:{args.rank % torch.cuda.device_count()}" if args.rank >= 0 and torch.cuda.is_available() else "cpu")
        source_dir = os.path.join(out_dir, "source")
        os.makedirs(source_dir, exist_ok=True)
        orig_out = args.output_dir
        args.output_dir = source_dir
        source_dir, names = _encode_audio_to_tokens(args, device, loader.samples)
        args.output_dir = orig_out
        _unload_and_clear_cuda()
    elif getattr(args, "token_dir", None) and os.path.isdir(args.token_dir):
        reason_files = sorted(glob.glob(os.path.join(args.token_dir, "*_reason.pt")))
        names = [os.path.basename(p).replace("_reason.pt", "") for p in reason_files]
        source_dir = args.token_dir
    else:
        raise ValueError("speech_s2s requires --audio, --audio_dir, or --token_dir (source reason/semantic .pt).")

    train_args, model, device = _load_config_and_llm(args)
    generator = Generator(
        model,
        train_args,
        audio_tokenizer_config=args.audio_tokenizer_config,
        audio_model_path=args.audio_model_path,
        text_tokenizer_path=args.text_tokenizer_path,
        is_cfg=getattr(args, "use_cfg", False),
    )
    text_tokenizer = generator._text_tokenizer
    task_prompt = _get_prompt_tensor(args, text_tokenizer)

    for sample in loader.samples:
        reason_path = sample.reason_path
        semantic_path = sample.semantic_path
        if reason_path is None or semantic_path is None or not reason_path.is_file() or not semantic_path.is_file():
            print(f"[Skip] {sample.source_id}: missing source tokens")
            continue
        reason = torch.load(reason_path, map_location="cpu")
        semantic = torch.load(semantic_path, map_location="cpu")

        for edit in sample.edits:
            instruction_tokens = torch.tensor(
                text_tokenizer.tokenize(edit.instruction.strip()),
                dtype=torch.long,
            )
            d = {
                "reason_seq_1": reason,
                "semantic_seq_1": semantic,
                "reason_seq_2": reason,
                "semantic_seq_2": semantic,
                "text_seq": instruction_tokens,
            }

            reason_tokens, semantic_tokens = generator.generate_audio(
                task_prompt=task_prompt,
                task_name="speech_edit",
                d=d,
                keys=cond_keys,
                types=cond_types,
                temperature=args.temperature,
                topk=args.topk,
                cfg_scale=args.cfg_scale,
            )
            edit.reason_path = generated_dir / f"{edit.output_id}_reason.pt"
            edit.semantic_path = generated_dir / f"{edit.output_id}_semantic.pt"
            torch.save(reason_tokens.cpu(), edit.reason_path)
            torch.save(semantic_tokens.cpu(), edit.semantic_path)
            print(f"[Stage1] speech_edit {edit.output_id} -> {edit.reason_path}, {edit.semantic_path}")
    return str(generated_dir)

    

def run_generation_stage2(args):
    """Generation stage2: load ReasoningCodec, decode *_semantic.pt to wav."""
    rank = getattr(args, "rank", 0)
    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}" if rank >= 0 and torch.cuda.is_available() else "cpu")
    codec = _load_codec(args, device)
    # validar carpeta tokens
    token_dir = getattr(args, "token_dir", None) or args.output_dir
    if not os.path.isdir(token_dir):
        raise ValueError(f"La carpeta de tokens no existe: {token_dir}")
    
    reason_files = sorted(glob.glob(os.path.join(token_dir, "*_reason.pt")))
    if not reason_files:
        raise ValueError(f"No se encontraron archivos *_reason.pt en: {token_dir}")

    names = [os.path.basename(p).replace("_reason.pt", "") for p in reason_files]
    wav_dir = getattr(args, "wav_dir", None) or os.path.join(token_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    steps = getattr(args, "codec_steps", 25)
    for name in names:
        semantic_path = os.path.join(token_dir, f"{name}_semantic.pt")
        if not os.path.isfile(semantic_path):
            print(f"[Skip] {name}: missing {semantic_path}")
            continue
        rec_codec = torch.load(semantic_path, map_location=device)
        wave = codec.detokenize_no_reason(rec_codec, return_reasoning_text=False, steps=steps)
        wav_path = os.path.join(wav_dir, f"{name}.wav")
        torchaudio.save(wav_path, wave.cpu(), codec.sample_rate)
        print(f"[Stage2] {name} -> {wav_path}")
    return wav_dir


# --------------- Arguments and entry ---------------
def get_parser():
    p = argparse.ArgumentParser(description="Speech Edit Inference (generation task: (text->wav))")
    p.add_argument("--stage", type=str, default="all", choices=["1", "2", "all"],
                   help="Generation only: 1=LLM->tokens, 2=codec->wav, all=both (unload LLM in between)")
    # Understanding inputs
    p.add_argument("--dataset", choices=AudioLoader.DATASETS, default=None)
    p.add_argument("--max_samples", type=int, default=None, help="Maximum dataset source audios")
    p.add_argument("--audio", type=str, default=None, help="Single wav path (understanding)")
    p.add_argument("--audio_dir", type=str, default=None, help="Dir of wavs (understanding)")
    p.add_argument("--reason_pt", type=str, default=None, help="Pre-tokenized reason.pt (understanding, skip encode)")
    p.add_argument("--semantic_pt", type=str, default=None, help="Pre-tokenized semantic.pt (understanding)")
    p.add_argument("--question", type=str, default=None, help="Question text for audio_understanding")
    p.add_argument("--question_file", type=str, default=None, help="Question per line or single question file")
    # Generation inputs
    p.add_argument("--text", type=str, default="", help="Single input text (generation)")
    p.add_argument("--text_file", type=str, default=None, help="One text per line (generation)")
    # Output
    p.add_argument("--output_dir", type=str, default="./multi_task_out")
    p.add_argument("--results", type=str, default=None, help="Text results path (understanding)")
    p.add_argument("--token_dir", type=str, default=None)
    p.add_argument("--wav_dir", type=str, default=None)
    # Prompt
    p.add_argument("--prompt_text", type=str, default=None)
    p.add_argument("--prompt_json", type=str, default=None, help="e.g. prompts/audio_tasks_prompts.json")
    # LLM
    p.add_argument("--llm_train_config", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--exp_dir", type=str, default=None)
    p.add_argument("--text_tokenizer_path", type=str, default=None)
    p.add_argument("--audio_tokenizer_config", type=str, default=None)
    p.add_argument("--audio_model_path", type=str, default=None)
    p.add_argument("--use_cfg", type=str2bool, default=False)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--cfg_scale", type=float, default=1.0)
    p.add_argument("--decode_type", type=str, default="greedy", choices=["greedy", "ngram", "beamsearch"])
    # Codec
    p.add_argument("--codec_config", type=str, default=None)
    p.add_argument("--codec_ckpt", type=str, default=None)
    p.add_argument("--music_ssl_folder", type=str, default=None)
    p.add_argument("--codec_steps", type=int, default=50)
    p.add_argument("--codec_duration", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=888)
    p.add_argument("--rank", type=int, default=0)
    return p


def main():
    parser = get_parser()
    args = parser.parse_args()
    loader = None
    if args.stage in ("1", "all"):
        if args.dataset is None:
            raise ValueError("Stage 1 requires --dataset and --audio_dir to prepare AudioLoader.")
        if args.audio or args.token_dir:
            raise ValueError("With --dataset, use --audio_dir without --audio or --token_dir.")
        loader = AudioLoader(args.audio_dir, args.dataset, max_samples=args.max_samples)
        loader.prepare_samples()
        print(f"[AudioLoader] Inicializado: {len(loader.samples)} audios preparados.")

        # validaciones input para speech edit
        has_src_audio = (
            args.audio and os.path.isfile(args.audio)
            or (args.audio_dir and os.path.isdir(args.audio_dir))
            or (args.token_dir and os.path.isdir(args.token_dir))
        )
    
        if not has_src_audio:
            raise ValueError(
                f"speech edit task requires --audio, --audio_dir, or --token_dir."
            )
        if args.text_file:
            raise ValueError("speech_edit uses dataset edit instructions, not --text_file.")
        if args.text and args.text.strip():
            raise ValueError("Dataset editing uses EditRequest instructions; omit --text.")
    
        if not args.llm_train_config or not args.text_tokenizer_path:
            raise ValueError("Set --llm_train_config and --text_tokenizer_path.")
        if not (args.prompt_text or (args.prompt_json and os.path.isfile(args.prompt_json))):
            raise ValueError("Set --prompt_text or --prompt_json.")
        if ((args.audio or args.audio_dir)
            and (not args.codec_config or not args.codec_ckpt)
        ):
            raise ValueError("For raw audio, set --codec_config and --codec_ckpt.")

        # cuando acaba la generacion del stage 1, se devuelve el path donde se ha guardado
        # los tokens de reason y semantic del codec 
        generated_dir = run_generation_stage1(args, loader)
        if args.stage == "1":
            print("[Done] Stage 1 only. Run with --stage 2 --token_dir ... to decode to wav.")
            return
        _unload_and_clear_cuda()
        args.token_dir = generated_dir

    if args.stage in ("2", "all"):
        if not args.codec_config or not args.codec_ckpt:
            raise ValueError("For stage 2 or all set --codec_config and --codec_ckpt.")
        if args.stage == "2" and not args.token_dir:
            args.token_dir = os.path.join(args.output_dir, "generated")
        if not args.wav_dir:
            args.wav_dir = os.path.join(args.output_dir, "wavs")
        run_generation_stage2(args)
    print("[Done] Generation pipeline finished.")
    return


if __name__ == "__main__":
    main()

