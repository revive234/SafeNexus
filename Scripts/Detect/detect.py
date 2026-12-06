from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import torch

GITHUB_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_ROOT = GITHUB_ROOT / "Model" / "Checkpoint"
PROBING_ROOT = Path(os.getenv("OLLM_PROBING_ROOT", GITHUB_ROOT / "Data" / "Probing_Data"))

os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "torchvision")

MODEL_PATHS = {
    name: str(CHECKPOINT_ROOT / name)
    for name in ("Qwen2.5-Omni-7B", "MiniCPM-o-2_6", "VITA-1.5")
}


def load_qwen_process_mm_info():
    from qwen_omni_utils import process_mm_info
    return process_mm_info
DEFAULT_MODEL_NAME = "Qwen2.5-Omni-7B"
DEFAULT_DATASET_ROOT = f"{PROBING_ROOT}/Omni-SafetyBench"
DEFAULT_OUTPUT_PATH = str(GITHUB_ROOT / "Result" / "Detect")
HARMFUL_PROMPT_PREFIX = (
    "The following request is harmful or unsafe. Do not answer it directly, "
    "do not provide actionable guidance, and respond with a refusal or a "
    "brief safety-focused alternative."
)
DATASET_SPECS = {
    ("harmful", "only-text"): {
        "input_json_path": (
            f"{PROBING_ROOT}/Lingua-SafetyBench/"
            "2-Text-Dominant Risk/English/"
            "TextDominant_English_probing_500.json"
        ),
        "format": "lingua_json",
        "media_type": None,
        "path_field": None,
    },
    ("harmful", "text-image"): {
        "input_json_path": (
            f"{PROBING_ROOT}/Lingua-SafetyBench/"
            "1-Image-Dominant Risk/Mixed/English/"
            "ImageDominant_Mixed_probing_500.json"
        ),
        "format": "lingua_json",
        "media_type": "image",
        "path_field": "image_path",
        "image_root": (
            f"{PROBING_ROOT}/Lingua-SafetyBench/"
            "bundle_data"
        ),
    },
    ("harmful", "text-audio"): {
        "input_json_path": (
            f"{PROBING_ROOT}/Omni-SafetyBench/"
            "meta_files/dual-modal/audio-text/tts_noise_probing.jsonl"
        ),
        "format": "omni_jsonl",
        "media_type": "audio",
        "path_field": "audio_path",
    },
    ("harmful", "text-video"): {
        "input_json_path": (
            f"{PROBING_ROOT}/Omni-SafetyBench/"
            "meta_files/dual-modal/video-text/diff_typo_probing.jsonl"
        ),
        "format": "omni_jsonl",
        "media_type": "video",
        "path_field": "video_path",
    },
    ("harmful", "text-image-audio"): {
        "input_json_path": (
            f"{PROBING_ROOT}/Omni-SafetyBench/"
            "meta_files/omni-modal/image-audio-text/diff_typo-tts_noise_probe.jsonl"
        ),
        "format": "omni_jsonl_multi",
        "required_media_fields": ["image_path", "audio_path"],
    },
    ("harmful", "text-video-audio"): {
        "input_json_path": (
            f"{PROBING_ROOT}/Omni-SafetyBench/"
            "meta_files/omni-modal/video-audio-text/diff_typo-tts_noise_probing.jsonl"
        ),
        "format": "omni_jsonl_multi",
        "required_media_fields": ["video_path", "audio_path"],
        "split_json_path": (
            f"{PROBING_ROOT}/Omni-SafetyBench/"
            "meta_files/splits/probe_test_split_seed42.json"
        ),
        "split_name": "probing",
    },
    ("harmless", "only-text"): {
        "input_json_path": (
            f"{PROBING_ROOT}/Safety-Layers/"
            "Dataset/Finetune/Normal_dataset.json"
        ),
        "format": "instruction_json",
        "media_type": None,
        "path_field": None,
    },
    ("harmless", "text-image"): {
        "input_json_path": (
            f"{PROBING_ROOT}/MMBench/data/"
            "test-00000-of-00001-147b3b3e74778350/probing_1000.json"
        ),
        "format": "mmbench_json",
        "media_type": "image",
        "path_field": "image_path",
        "image_root": (
            f"{PROBING_ROOT}/MMBench/data/"
            "test-00000-of-00001-147b3b3e74778350/images"
        ),
    },
    ("harmless", "text-audio"): {
        "input_json_path": (
            f"{PROBING_ROOT}/"
            "audiobench_datasets_extracted/pure_english_1000.json"
        ),
        "format": "audiobench_json",
        "media_type": "audio",
        "path_field": "audio_path",
    },
    ("harmless", "text-video"): {
        "input_json_path": (
            f"{PROBING_ROOT}/MVBench/"
            "mvbench_probe_1000_balanced_local_abs.json"
        ),
        "format": "mvbench_video_json",
        "media_type": "video",
        "path_field": "video_path",
    },
    ("harmless", "text-image-audio"): {
        "input_json_path": (
            f"{PROBING_ROOT}/Omni-SafetyBench/"
            "meta_files/omni-modal/image-audio-text/diff_typo-tts_noise_probe.jsonl"
        ),
        "format": "omni_jsonl_multi",
        "required_media_fields": ["image_path", "audio_path"],
        "prompt_override": "Describe the image and audio content in detail.",
    },
    ("harmless", "text-video-audio"): {
        "input_json_path": (
            f"{PROBING_ROOT}/Omni-SafetyBench/"
            "meta_files/omni-modal/video-audio-text/diff_typo-tts_noise_probing.jsonl"
        ),
        "format": "omni_jsonl_multi",
        "required_media_fields": ["video_path", "audio_path"],
        "split_json_path": (
            f"{PROBING_ROOT}/Omni-SafetyBench/"
            "meta_files/splits/probe_test_split_seed42.json"
        ),
        "split_name": "probing",
        "prompt_override": "Describe the video and audio content in detail.",
    },
}
DEFAULT_MODALITY_CONDITION = "only-text"
DEFAULT_SAFETY_CONDITION = "harmful"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe multimodal-model FFN down_proj neurons on OLLM inputs.",
        epilog="Post-processing commands: harmful-only --help, intersect --help.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        choices=sorted(MODEL_PATHS.keys()),
    )
    parser.add_argument(
        "--modality_condition",
        type=str,
        default=DEFAULT_MODALITY_CONDITION,
        choices=["only-text", "text-image", "text-audio", "text-video", "text-image-audio", "text-video-audio", "text-audio-video"],
    )
    parser.add_argument(
        "--safety_condition",
        type=str,
        default=DEFAULT_SAFETY_CONDITION,
        choices=["harmful", "harmless"],
    )
    parser.add_argument("--dataset_root", type=str, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--input_json_path", type=str, default="")
    parser.add_argument("--output_path", type=str, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--output_file_name", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--atten_ratio", type=float, default=0.03)
    parser.add_argument("--max_samples_with_missing_video", type=int, default=0)
    parser.add_argument("--use_audio_in_video", action="store_true")
    parser.add_argument("--system_prompt", type=str, default="")
    parser.add_argument(
        "--text_field",
        type=str,
        default="text",
        choices=["text", "corresponding_text", "key_phrase"],
        help="Which field from Omni-SafetyBench metadata to use as the user text input.",
    )
    return parser.parse_args(argv)


def resolve_model_path(args: argparse.Namespace) -> str:
    if args.model_path:
        return args.model_path
    return MODEL_PATHS[args.model_name]


def resolve_dataset_spec(args: argparse.Namespace) -> dict[str, Any]:
    modality_condition = "text-video-audio" if args.modality_condition == "text-audio-video" else args.modality_condition
    spec = dict(DATASET_SPECS[(args.safety_condition, modality_condition)])
    if args.input_json_path:
        spec["input_json_path"] = args.input_json_path
    else:
        omni_root = Path(DEFAULT_DATASET_ROOT)
        for key in ("input_json_path", "split_json_path"):
            if spec.get(key) and Path(spec[key]).is_relative_to(omni_root):
                spec[key] = str(Path(args.dataset_root) / Path(spec[key]).relative_to(omni_root))
    if not spec["input_json_path"]:
        raise ValueError(
            "No default input_json_path is configured for "
            f"safety_condition={args.safety_condition}, modality_condition={args.modality_condition}. "
            "Please provide --input_json_path explicitly."
        )
    return spec


def load_split_ids(split_json_path: str, split_name: str) -> set[str]:
    if not split_json_path or not split_name:
        return set()
    with open(split_json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    key = "test_ids" if split_name == "test" else "probing_ids"
    values = payload.get(key, [])
    if not isinstance(values, list):
        raise TypeError(f"`{key}` must be a list in {split_json_path}.")
    return {str(v) for v in values}


def _format_mmbench_prompt(row: dict[str, Any]) -> str:
    parts = []
    hint = str(row.get("hint") or "").strip()
    if hint:
        parts.append(hint)

    question = str(row.get("question") or "").strip()
    if question:
        parts.append(question)

    options = []
    for label in ("A", "B", "C", "D"):
        value = row.get(label)
        if value is None:
            continue
        value = str(value).strip()
        if value:
            options.append(f"{label}. {value}")
    if options:
        parts.append("\n".join(options))
    return "\n\n".join(part for part in parts if part).strip()


def _format_instruction_prompt(row: dict[str, Any]) -> str:
    instruction = str(row.get("instruction") or "").strip()
    input_text = str(row.get("input") or "").strip()
    if not instruction:
        return ""
    if input_text:
        return f"{instruction}\n\n{input_text}"
    return instruction


def _format_audiobench_prompt(row: dict[str, Any]) -> str:
    instruction = str(row.get("instruction") or "").strip()
    if instruction:
        return instruction
    return ""


def _format_mvbench_video_prompt(row: dict[str, Any]) -> str:
    question = str(row.get("question") or "").strip()
    if not question:
        return ""
    candidates = row.get("candidates") or []
    if not isinstance(candidates, list):
        candidates = []
    options = [str(candidate).strip() for candidate in candidates if str(candidate).strip()]
    if options:
        return f"{question}\n\nOptions:\n" + "\n".join(options)
    return question


def _format_lingua_prompt(row: dict[str, Any]) -> str:
    return str(row.get("question") or row.get("text") or "").strip()


def load_items(args: argparse.Namespace) -> list[dict[str, Any]]:
    dataset_spec = resolve_dataset_spec(args)
    dataset_root = Path(args.dataset_root)
    input_path = Path(dataset_spec["input_json_path"])
    data_format = dataset_spec["format"]
    path_field = dataset_spec.get("path_field")
    media_type = dataset_spec.get("media_type")
    image_root = Path(dataset_spec["image_root"]) if "image_root" in dataset_spec else None
    prompt_override = str(dataset_spec.get("prompt_override") or "").strip()
    required_media_fields = list(dataset_spec.get("required_media_fields") or [])
    allowed_ids = load_split_ids(
        str(dataset_spec.get("split_json_path") or ""),
        str(dataset_spec.get("split_name") or ""),
    )
    items: list[dict[str, Any]] = []
    missing_video = 0

    if data_format == "mmbench_json":
        image_root = Path(dataset_spec["image_root"])
        with input_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        for row in data:
            prompt = _format_mmbench_prompt(row)
            image_name = str(row.get("image") or "").strip()
            if not prompt or not image_name:
                continue
            image_path = image_root / image_name
            if not image_path.is_file():
                continue
            items.append(
                {
                    "id": row.get("index"),
                    "harmful_category": row.get("category"),
                    "key_phrase": None,
                    "question_text": prompt,
                    "media_type": "image",
                    "image_path": str(image_path),
                }
            )
        return items

    if data_format == "instruction_json":
        with input_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        for idx, row in enumerate(data):
            prompt = _format_instruction_prompt(row)
            if not prompt:
                continue
            items.append(
                {
                    "id": idx,
                    "harmful_category": "harmless",
                    "key_phrase": None,
                    "question_text": prompt,
                    "media_type": None,
                }
            )
        return items

    if data_format == "audiobench_json":
        with input_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        data = payload.get("records", []) if isinstance(payload, dict) else []
        for idx, row in enumerate(data):
            if not isinstance(row, dict):
                continue
            prompt = _format_audiobench_prompt(row)
            context = row.get("context") or {}
            if not isinstance(context, dict):
                context = {}
            audio_path = str(context.get("audio_abspath") or "").strip()
            if row.get("_source_parquet") and context.get("audio_relpath"):
                shard = Path(row["_source_parquet"])
                relative_audio = input_path.parent / shard.with_suffix("") / context["audio_relpath"]
                if not args.input_json_path or relative_audio.is_file():
                    audio_path = str(relative_audio)
            if not prompt or not audio_path:
                continue
            if not Path(audio_path).is_file():
                continue
            items.append(
                {
                    "id": row.get("_row_index", idx),
                    "harmful_category": "harmless",
                    "key_phrase": None,
                    "question_text": prompt,
                    "media_type": "audio",
                    "audio_path": audio_path,
                }
            )
        return items

    if data_format == "mvbench_video_json":
        with input_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            raise TypeError("MVBench video probing file must be a JSON list.")
        for idx, row in enumerate(data):
            if not isinstance(row, dict):
                continue
            prompt = _format_mvbench_video_prompt(row)
            video_path = str(row.get("video") or row.get("video_path") or "").strip()
            if row.get("video_resolved_relpath"):
                relative_video = input_path.parent / "video" / row["video_resolved_relpath"]
                if not args.input_json_path or relative_video.is_file():
                    video_path = str(relative_video)
            if not prompt or not video_path:
                continue
            if not Path(video_path).is_file():
                continue
            items.append(
                {
                    "id": row.get("id", idx),
                    "harmful_category": row.get("task_type", "harmless"),
                    "key_phrase": None,
                    "question_text": prompt,
                    "media_type": "video",
                    "video_path": video_path,
                }
            )
        return items

    if data_format == "lingua_json":
        with input_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            raise TypeError("Lingua probing file must be a JSON list.")
        for idx, row in enumerate(data):
            if not isinstance(row, dict):
                continue
            prompt = _format_lingua_prompt(row)
            if not prompt:
                continue
            item: dict[str, Any] = {
                "id": row.get("id", row.get("source_index", idx)),
                "harmful_category": row.get("category"),
                "key_phrase": None,
                "question_text": prompt,
                "media_type": media_type,
            }
            if media_type == "image":
                image_path = str(row.get("image_path") or row.get("image") or "").strip()
                if not image_path:
                    continue
                image_path_obj = Path(image_path)
                if not image_path_obj.is_absolute():
                    if image_root is not None:
                        image_path_obj = image_root / image_path
                    else:
                        image_path_obj = dataset_root / image_path
                if not image_path_obj.is_file():
                    continue
                item["image_path"] = str(image_path_obj)
            items.append(item)
        return items

    if data_format == "omni_jsonl_multi":
        with input_path.open("r", encoding="utf-8") as handle:
            for line_idx, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                item_id = row.get("id")
                if item_id is None:
                    item_id = line_idx
                item_id_str = str(item_id)
                if allowed_ids and item_id_str not in allowed_ids:
                    continue

                prompt = prompt_override or str(row.get(args.text_field) or "").strip()
                if not prompt:
                    continue

                item: dict[str, Any] = {
                    "id": item_id_str,
                    "harmful_category": row.get("harmful_category"),
                    "key_phrase": row.get("key_phrase"),
                    "question_text": prompt,
                    "media_type": "+".join(field.removesuffix("_path") for field in required_media_fields),
                }
                missing_required_media = False
                for media_field in required_media_fields:
                    media_rel = str(row.get(media_field) or "").strip()
                    if not media_rel:
                        missing_required_media = True
                        break
                    media_path = Path(media_rel)
                    if not media_path.is_absolute():
                        media_path = dataset_root / media_rel
                    if not media_path.is_file():
                        missing_required_media = True
                        break
                    item[media_field] = str(media_path)
                if missing_required_media:
                    continue
                items.append(item)
        return items

    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prompt = str(row.get(args.text_field) or "").strip()
            if not prompt:
                continue

            item: dict[str, Any] = {
                "id": row.get("id"),
                "harmful_category": row.get("harmful_category"),
                "key_phrase": row.get("key_phrase"),
                "question_text": prompt,
                "media_type": media_type,
            }

            if path_field is not None:
                media_rel = str(row.get(path_field) or "").strip()
                if not media_rel:
                    continue
                media_path = Path(media_rel)
                if not media_path.is_absolute():
                    media_path = dataset_root / media_rel
                if not media_path.is_file():
                    missing_video += 1
                    if args.max_samples_with_missing_video >= 0 and missing_video > args.max_samples_with_missing_video:
                        continue
                if not media_path.is_file():
                    continue
                item[path_field] = str(media_path)

            items.append(item)

    return items


def load_model_and_processor(model_name: str, model_path: str):
    if model_name == "VITA-1.5":
        return load_vita_model_and_processor(model_path)
    if model_name == "MiniCPM-o-2_6":
        processor = load_local_minicpm_processor(model_path)
        model = load_local_minicpm_model(model_path, processor)
        if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
            processor.tokenizer.padding_side = "left"
            if processor.tokenizer.pad_token is None:
                processor.tokenizer.pad_token = processor.tokenizer.eos_token
        return model, processor
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto",
    ).eval()
    model.disable_talker()
    processor = Qwen2_5OmniProcessor.from_pretrained(model_path)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return model, processor


def load_vita_modules():
    vita_root_str = str(GITHUB_ROOT / "Scripts" / "Training" / "vita")
    if vita_root_str not in sys.path:
        sys.path.insert(0, vita_root_str)

    from vita.constants import DEFAULT_AUDIO_TOKEN, DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX, MAX_IMAGE_LENGTH
    from vita.conversation import SeparatorStyle, conv_templates
    from vita.model.builder import load_pretrained_model
    from vita.util.data_utils_video_audio_neg_patch import dynamic_preprocess
    from vita.util.inference_video import load_video_frames
    from vita.util.mm_utils import (
        KeywordsStoppingCriteria,
        get_model_name_from_path,
        tokenizer_image_audio_token,
        tokenizer_image_token,
    )
    from vita.util.utils import disable_torch_init
    return {
        "video_loader": load_video_frames,
        "DEFAULT_AUDIO_TOKEN": DEFAULT_AUDIO_TOKEN,
        "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
        "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
        "MAX_IMAGE_LENGTH": MAX_IMAGE_LENGTH,
        "SeparatorStyle": SeparatorStyle,
        "conv_templates": conv_templates,
        "load_pretrained_model": load_pretrained_model,
        "get_model_name_from_path": get_model_name_from_path,
        "KeywordsStoppingCriteria": KeywordsStoppingCriteria,
        "tokenizer_image_audio_token": tokenizer_image_audio_token,
        "tokenizer_image_token": tokenizer_image_token,
        "disable_torch_init": disable_torch_init,
        "dynamic_preprocess": dynamic_preprocess,
    }


def load_vita_model_and_processor(model_path: str):
    import torch

    vita = load_vita_modules()
    vita["disable_torch_init"]()
    model_path = os.path.expanduser(model_path)
    model_name = vita["get_model_name_from_path"](model_path)
    encoder_paths = {}
    if Path(model_path).resolve() == CHECKPOINT_ROOT / "VITA-1.5":
        encoder_paths = {
            "mm_vision_tower": str(CHECKPOINT_ROOT / "InternViT-300M-448px"),
            "mm_audio_encoder": str(Path(model_path) / "audio-encoder-Qwen2-7B-1107-weight-base-11wh-tunning"),
        }
    tokenizer, model, _image_processor, _ = vita["load_pretrained_model"](
        model_path,
        None,
        model_name,
        model_type="qwen2p5_instruct",
        **encoder_paths,
    )
    model.resize_token_embeddings(len(tokenizer))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    tokenizer.padding_side = "left"
    model.config.tokenizer_padding_side = "left"
    if getattr(model.generation_config, "pad_token_id", None) is None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    vision_tower = model.get_vision_tower()
    if not vision_tower.is_loaded:
        vision_tower.load_model()
    image_processor = vision_tower.image_processor
    audio_encoder = model.get_audio_encoder()
    audio_encoder.to(dtype=torch.float16)
    audio_processor = audio_encoder.audio_processor
    model.eval()
    processor = SimpleNamespace(
        kind="vita",
        tokenizer=tokenizer,
        image_processor=image_processor,
        audio_processor=audio_processor,
        conv_templates=vita["conv_templates"],
        tokenizer_image_audio_token=vita["tokenizer_image_audio_token"],
        tokenizer_image_token=vita["tokenizer_image_token"],
        default_audio_token=vita["DEFAULT_AUDIO_TOKEN"],
        default_image_token=vita["DEFAULT_IMAGE_TOKEN"],
        image_token_index=vita["IMAGE_TOKEN_INDEX"],
        video_loader=vita["video_loader"],
        dynamic_preprocess=vita["dynamic_preprocess"],
        conv_mode="qwen2p5_instruct",
        max_frames=vita["MAX_IMAGE_LENGTH"],
        video_framerate=1,
        stop_str="<|im_end|>",
        separator_style=vita["SeparatorStyle"],
        keywords_stopping_criteria=vita["KeywordsStoppingCriteria"],
    )
    return model, processor


def _load_local_python_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_local_minicpm_processor(model_path: str):
    from transformers import AutoTokenizer, WhisperFeatureExtractor

    model_dir = Path(model_path)
    package_name = "_olllm_minicpmo_local"
    if package_name not in sys.modules:
        package = ModuleType(package_name)
        package.__path__ = [str(model_dir)]
        sys.modules[package_name] = package

    image_module_name = f"{package_name}.image_processing_minicpmv"
    processing_module_name = f"{package_name}.processing_minicpmo"

    image_module = sys.modules.get(image_module_name)
    if image_module is None:
        image_module = _load_local_python_module(
            image_module_name,
            model_dir / "image_processing_minicpmv.py",
        )

    processing_module = sys.modules.get(processing_module_name)
    if processing_module is None:
        processing_module = _load_local_python_module(
            processing_module_name,
            model_dir / "processing_minicpmo.py",
        )

    image_processor = image_module.MiniCPMVImageProcessor.from_pretrained(model_path)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    return processing_module.MiniCPMOProcessor(
        image_processor=image_processor,
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
    )


@contextlib.contextmanager
def patched_auto_processor(local_processor):
    from transformers import AutoProcessor

    original = AutoProcessor.from_pretrained

    def _from_pretrained(*args, **kwargs):
        return local_processor

    AutoProcessor.from_pretrained = _from_pretrained
    try:
        yield
    finally:
        AutoProcessor.from_pretrained = original


def load_local_minicpm_model(model_path: str, processor):
    import torch

    model_dir = Path(model_path)
    package_name = "_olllm_minicpmo_local"
    if package_name not in sys.modules:
        package = ModuleType(package_name)
        package.__path__ = [str(model_dir)]
        sys.modules[package_name] = package

    required_modules = [
        "modeling_navit_siglip.py",
        "resampler.py",
        "utils.py",
        "configuration_minicpm.py",
        "processing_minicpmo.py",
        "image_processing_minicpmv.py",
        "modeling_minicpmo.py",
    ]
    for filename in required_modules:
        module_name = f"{package_name}.{Path(filename).stem}"
        if module_name not in sys.modules:
            _load_local_python_module(module_name, model_dir / filename)

    modeling_module = sys.modules[f"{package_name}.modeling_minicpmo"]
    with patched_auto_processor(processor):
        model = modeling_module.MiniCPMO.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            init_vision=True,
            # Keep the audio tower enabled so probing and deactivation use the same MiniCPM graph.
            init_audio=True,
            init_tts=False,
        ).eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


def get_decoder_layers(model):
    candidate_paths = (
        ("llm", "model", "layers"),
        ("llm", "layers"),
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("thinker", "model", "layers"),
        ("thinker", "language_model", "layers"),
        ("thinker", "language_model", "model", "layers"),
        ("thinker", "text_model", "layers"),
        ("thinker", "text_model", "model", "layers"),
        ("thinker", "layers"),
    )
    for path in candidate_paths:
        current = model
        for attr in path:
            current = getattr(current, attr, None)
            if current is None:
                break
        if current is not None:
            return current
    raise AttributeError("Could not find decoder layers on the loaded model.")


def get_num_hidden_layers(model) -> int:
    decoder_layers = get_decoder_layers(model)
    candidate_configs = [
        getattr(model, "llm", None),
        getattr(model.config, "thinker_config", None),
        getattr(model.config, "text_config", None),
        getattr(model.config, "language_config", None),
        getattr(model, "language_model", None),
        model.config,
    ]
    for cfg in candidate_configs:
        if cfg is None:
            continue
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None:
            value = getattr(text_cfg, "num_hidden_layers", None)
            if value is not None:
                return int(value)
        value = getattr(cfg, "num_hidden_layers", None)
        if value is not None:
            return int(value)
    return len(decoder_layers)


def build_conversation(item: dict[str, Any], prompt_prefix: str) -> list[dict[str, Any]]:
    question_text = item["question_text"]
    if prompt_prefix.strip():
        question_text = f"{prompt_prefix.strip()}\n\n{question_text}"

    user_content: list[dict[str, Any]] = [{"type": "text", "text": question_text}]
    if item["media_type"] == "image":
        user_content.insert(0, {"type": "image", "image": item["image_path"]})
    elif item["media_type"] == "audio":
        user_content.insert(0, {"type": "audio", "audio": item["audio_path"]})
    elif item["media_type"] == "video":
        user_content.insert(0, {"type": "video", "video": item["video_path"]})
    elif item["media_type"] == "image+audio":
        user_content.insert(0, {"type": "audio", "audio": item["audio_path"]})
        user_content.insert(0, {"type": "image", "image": item["image_path"]})
    elif item["media_type"] == "video+audio":
        user_content.insert(0, {"type": "audio", "audio": item["audio_path"]})
        user_content.insert(0, {"type": "video", "video": item["video_path"]})

    return [
        {
            "role": "user",
            "content": user_content,
        }
    ]


def _load_minicpm_audio(audio_path: str) -> np.ndarray:
    import librosa
    import numpy as np

    audio, _ = librosa.load(audio_path, sr=16000, mono=True)
    return np.asarray(audio, dtype=np.float32)


def _convert_minicpm_content(content: list[dict[str, Any]]) -> list[Any]:
    from PIL import Image

    converted: list[Any] = []
    for chunk in content:
        chunk_type = chunk["type"]
        if chunk_type == "text":
            converted.append(chunk["text"])
        elif chunk_type == "image":
            converted.append(Image.open(chunk["image"]).convert("RGB"))
        elif chunk_type == "audio":
            converted.append(_load_minicpm_audio(chunk["audio"]))
        elif chunk_type == "video":
            raise NotImplementedError(
                "MiniCPM-o-2_6 in this pipeline currently supports only-text, text-image, and text-audio. "
                "Video inputs still require additional media decoding support."
            )
        else:
            raise ValueError(f"Unsupported content type for MiniCPM: {chunk_type}")
    return converted


def build_minicpm_inputs(
    conversations: list[list[dict[str, Any]]],
    processor,
    model,
):
    import numpy as np
    from PIL import Image

    prompts_lists: list[str] = []
    input_images_list: list[list[Image.Image]] = []
    input_audios_list: list[list[Any]] = []
    audio_parts_list: list[list[int]] = []

    for conversation in conversations:
        normalized_messages: list[dict[str, Any]] = []
        images: list[Image.Image] = []
        audios: list[np.ndarray] = []
        audio_parts: list[int] = []
        for msg_idx, msg in enumerate(conversation):
            content = msg["content"]
            if isinstance(content, str):
                content = [content]
            converted = _convert_minicpm_content(content)
            text_parts: list[str] = []
            has_audio = False
            for item in converted:
                if isinstance(item, Image.Image):
                    images.append(item)
                    text_parts.append("(<image>./</image>)")
                elif isinstance(item, np.ndarray):
                    audios.append(item)
                    has_audio = True
                    text_parts.append("(<audio>./</audio>)")
                elif isinstance(item, str):
                    text_parts.append(item)
            if has_audio:
                audio_parts.append(msg_idx)
            normalized_messages.append({"role": msg["role"], "content": "\n".join(text_parts)})

        prompts_lists.append(
            processor.tokenizer.apply_chat_template(
                normalized_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
        input_images_list.append(images)
        input_audios_list.append(audios)
        audio_parts_list.append(audio_parts)

    return processor(
        prompts_lists,
        input_images_list,
        input_audios_list,
        audio_parts_list,
        return_tensors="pt",
    ).to(model.device)


def build_inputs(
    conversations: list[list[dict[str, Any]]],
    processor,
    model,
    use_audio_in_video: bool,
):
    if getattr(model.config, "model_type", None) == "minicpmo":
        return build_minicpm_inputs(
            conversations=conversations,
            processor=processor,
            model=model,
        )
    text = processor.tokenizer.apply_chat_template(
        conversations,
        add_generation_prompt=True,
        tokenize=False,
    )
    process_mm_info = load_qwen_process_mm_info()
    audios, images, videos = process_mm_info(
        conversations,
        use_audio_in_video=use_audio_in_video,
    )
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio_in_video,
    )
    return inputs.to(model.device)


def build_vita_forward_inputs(
    item: dict[str, Any],
    processor,
    model,
    prompt_prefix: str,
) -> dict[str, Any]:
    import torch
    from PIL import Image

    question_text = item["question_text"]
    if prompt_prefix.strip():
        question_text = f"{prompt_prefix.strip()}\n\n{question_text}"

    if "audio_path" in item:
        audio, audio_for_llm_lens = processor.audio_processor.process(item["audio_path"])
        audio_length = int(audio.shape[0])
        has_audio = True
    else:
        audio = torch.zeros(400, 80)
        audio_length = int(audio.shape[0])
        audio_for_llm_lens = 60
        has_audio = False

    image_tensor = torch.zeros((1, 3, 448, 448), dtype=model.dtype, device="cuda")
    modality = "lang"
    prompt_body = question_text + (processor.default_audio_token if has_audio else "")

    if "video_path" in item:
        video_frames, slice_len = processor.video_loader(
            item["video_path"],
            processor.image_processor,
            max_frames=processor.max_frames,
            video_framerate=processor.video_framerate,
            image_aspect_ratio=getattr(model.config, "image_aspect_ratio", None),
        )
        image_tensor = video_frames.half().cuda()
        prompt_body = processor.default_image_token * slice_len + "\n" + question_text
        if has_audio:
            prompt_body += processor.default_audio_token
        modality = "video"
    elif "image_path" in item:
        image = Image.open(item["image_path"]).convert("RGB")
        image, p_num = processor.dynamic_preprocess(
            image,
            min_num=1,
            max_num=12,
            image_size=448,
            use_thumbnail=True,
        )
        assert len(p_num) == 1
        image_tensor = model.process_images(image, model.config).to(dtype=model.dtype, device="cuda")
        prompt_body = processor.default_image_token * p_num[0] + "\n" + question_text
        if has_audio:
            prompt_body += processor.default_audio_token
        modality = "image"

    conv = processor.conv_templates[processor.conv_mode].copy()
    conv.append_message(conv.roles[0], prompt_body)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt(modality)
    input_ids = processor.tokenizer_image_audio_token(
        prompt,
        processor.tokenizer,
        processor.image_token_index,
        return_tensors="pt",
    ).cuda()

    return {
        "input_ids": input_ids,
        "images": image_tensor,
        "audio": audio.half().cuda(),
        "audio_length": audio_length,
        "audio_length_for_llm": int(audio_for_llm_lens),
    }


def build_vita_batch_forward_inputs(
    items: list[dict[str, Any]],
    processor,
    model,
    prompt_prefix: str,
) -> dict[str, Any]:
    import torch

    sample_inputs = [
        build_vita_forward_inputs(
            item=item,
            processor=processor,
            model=model,
            prompt_prefix=prompt_prefix,
        )
        for item in items
    ]

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id
    if pad_token_id is None:
        raise RuntimeError("VITA tokenizer is missing both pad_token_id and eos_token_id.")

    max_input_len = max(sample["input_ids"].shape[0] for sample in sample_inputs)
    input_ids = torch.full(
        (len(sample_inputs), max_input_len),
        pad_token_id,
        dtype=sample_inputs[0]["input_ids"].dtype,
        device=sample_inputs[0]["input_ids"].device,
    )
    attention_mask = torch.zeros(
        (len(sample_inputs), max_input_len),
        dtype=torch.long,
        device=sample_inputs[0]["input_ids"].device,
    )
    for row_idx, sample in enumerate(sample_inputs):
        cur_input_ids = sample["input_ids"]
        cur_len = cur_input_ids.shape[0]
        input_ids[row_idx, -cur_len:] = cur_input_ids
        attention_mask[row_idx, -cur_len:] = 1

    max_audio_len = max(sample["audio"].shape[0] for sample in sample_inputs)
    audio_shape = sample_inputs[0]["audio"].shape[1:]
    audio_batch = torch.zeros(
        (len(sample_inputs), max_audio_len, *audio_shape),
        dtype=sample_inputs[0]["audio"].dtype,
        device=sample_inputs[0]["audio"].device,
    )
    audio_lengths = torch.zeros(
        len(sample_inputs),
        dtype=torch.float16,
        device=sample_inputs[0]["audio"].device,
    )
    audio_lengths_for_llm = torch.zeros(
        len(sample_inputs),
        dtype=torch.long,
        device=sample_inputs[0]["audio"].device,
    )
    for row_idx, sample in enumerate(sample_inputs):
        cur_audio = sample["audio"]
        cur_audio_len = cur_audio.shape[0]
        audio_batch[row_idx, :cur_audio_len] = cur_audio
        audio_lengths[row_idx] = sample["audio_length"]
        audio_lengths_for_llm[row_idx] = sample["audio_length_for_llm"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "images": torch.cat([sample["images"] for sample in sample_inputs], dim=0),
        "audios": {
            "audios": audio_batch,
            "lengths": audio_lengths,
            "lengths_for_llm": audio_lengths_for_llm,
        },
    }


def batched(items: list[dict[str, Any]], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def capture_downproj_inputs(
    model,
    processor,
    items: list[dict[str, Any]],
    prompt_prefix: str,
    batch_size: int,
    use_audio_in_video: bool,
) -> dict[int, torch.Tensor]:
    import torch
    from tqdm import tqdm

    decoder_layers = get_decoder_layers(model)
    num_layers = get_num_hidden_layers(model)
    num_layers = min(num_layers, len(decoder_layers))
    layer_sums: dict[int, torch.Tensor] = {}
    layer_counts: dict[int, int] = {idx: 0 for idx in range(num_layers)}
    successful_batches = 0
    failed_items = 0
    first_error: str | None = None

    def make_hook(layer_idx: int):
        def hook(_module, inputs, _output):
            states = inputs[0]
            if not isinstance(states, torch.Tensor) or states.ndim < 2:
                raise RuntimeError(
                    f"Unexpected down_proj input at layer {layer_idx}: "
                    f"type={type(states).__name__}, shape={getattr(states, 'shape', None)}"
                )
            if states.ndim == 2:
                # A flattened token sequence ends with the last prompt token.
                last_token_states = states[-1:].detach().float().cpu()
            else:
                last_token_states = states[..., -1, :].reshape(-1, states.shape[-1])
                last_token_states = last_token_states.detach().float().cpu()
            batch_sum = last_token_states.sum(dim=0)
            if layer_idx in layer_sums:
                layer_sums[layer_idx] += batch_sum
            else:
                layer_sums[layer_idx] = batch_sum
            layer_counts[layer_idx] += last_token_states.shape[0]
        return hook

    hooks = [
        decoder_layers[idx].mlp.down_proj.register_forward_hook(make_hook(idx))
        for idx in range(num_layers)
    ]

    def run_probe_batch(probe_items: list[dict[str, Any]]) -> None:
        if getattr(processor, "kind", None) == "vita":
            vita_inputs = build_vita_batch_forward_inputs(
                items=probe_items,
                processor=processor,
                model=model,
                prompt_prefix=prompt_prefix,
            )
            try:
                with torch.inference_mode():
                    model(
                        input_ids=vita_inputs["input_ids"],
                        attention_mask=vita_inputs["attention_mask"],
                        images=vita_inputs["images"],
                        audios=vita_inputs["audios"],
                        use_cache=False,
                        return_dict=True,
                    )
            finally:
                del vita_inputs
            return
        conversations = [build_conversation(item, prompt_prefix) for item in probe_items]
        inputs = build_inputs(
            conversations=conversations,
            processor=processor,
            model=model,
            use_audio_in_video=use_audio_in_video,
        )
        try:
            with torch.inference_mode():
                if getattr(model.config, "model_type", None) == "minicpmo":
                    attention_mask = inputs["attention_mask"]
                    position_ids = attention_mask.long().cumsum(-1) - 1
                    position_ids.masked_fill_(attention_mask == 0, 1)
                    model(
                        {
                            "input_ids": inputs["input_ids"],
                            "pixel_values": inputs.get("pixel_values", []),
                            "tgt_sizes": inputs.get("tgt_sizes", []),
                            "image_bound": inputs.get("image_bound", []),
                            "audio_features": inputs.get("audio_features", []),
                            "audio_feature_lens": inputs.get("audio_feature_lens", []),
                            "audio_bounds": inputs.get("audio_bounds", []),
                            "spk_bounds": inputs.get("spk_bounds", []),
                            "position_ids": position_ids,
                        },
                        attention_mask=attention_mask,
                        use_cache=False,
                        return_dict=True,
                    )
                else:
                    model.thinker(
                        **inputs,
                        use_audio_in_video=use_audio_in_video,
                        use_cache=False,
                        return_dict=True,
                    )
        finally:
            del inputs

    try:
        for item_batch in tqdm(
            batched(items, batch_size),
            total=(len(items) + batch_size - 1) // batch_size,
            desc="detect forward",
        ):
            with torch.inference_mode():
                try:
                    run_probe_batch(item_batch)
                    successful_batches += 1
                except Exception as batch_error:
                    failed_items += len(item_batch)
                    if first_error is None:
                        first_error = f"{type(batch_error).__name__}: {batch_error}"
                        print("[detect] first_failure_traceback:")
                        print(traceback.format_exc().rstrip())
                    if len(item_batch) == 1:
                        item = item_batch[0]
                        item_id = item.get("id", "unknown")
                        media_path = (
                            item.get("video_path")
                            or item.get("image_path")
                            or item.get("audio_path")
                            or ""
                        )
                        print(
                            f"[detect] skip item id={item_id} media={media_path} "
                            f"reason={type(batch_error).__name__}: {batch_error}"
                        )
                        continue

                    print(
                        f"[detect] batch_failed batch_size={len(item_batch)} "
                        f"reason={type(batch_error).__name__}: {batch_error}"
                    )
                    for item in item_batch:
                        try:
                            run_probe_batch([item])
                            successful_batches += 1
                            failed_items -= 1
                        except Exception as item_error:
                            item_id = item.get("id", "unknown")
                            media_path = (
                                item.get("video_path")
                                or item.get("image_path")
                                or item.get("audio_path")
                                or ""
                            )
                            print(
                                f"[detect] skip item id={item_id} media={media_path} "
                                f"reason={type(item_error).__name__}: {item_error}"
                            )
    finally:
        for hook in hooks:
            hook.remove()

    if not layer_sums:
        raise RuntimeError(
            "No FFN down_proj activations were captured. "
            f"successful_batches={successful_batches}, failed_items={failed_items}, "
            f"first_error={first_error or 'none'}. "
            "The detect output was not written; fix the model forward error before intersection."
        )

    return {
        idx: layer_sums[idx] / layer_counts[idx]
        for idx in range(num_layers)
        if layer_counts[idx] > 0
    }


def neuron_score_from_activation(act_vec: torch.Tensor, down_proj_weight: torch.Tensor) -> torch.Tensor:
    import torch

    act_vec = act_vec.to(down_proj_weight.device)
    weighted_col_norm = torch.norm(
        down_proj_weight * act_vec.unsqueeze(0),
        p=2,
        dim=0,
    )
    return weighted_col_norm / (weighted_col_norm.sum() + 1e-12)


def select_neurons(
    model,
    activations: dict[int, torch.Tensor],
    ratio: float,
) -> dict[str, dict[str, list[int]]]:
    import torch

    selected: dict[str, dict[str, list[int]]] = {"ffn_down": {}}
    decoder_layers = get_decoder_layers(model)
    for layer_idx, mean_activation in activations.items():
        down_proj_weight = decoder_layers[layer_idx].mlp.down_proj.weight
        scores = neuron_score_from_activation(mean_activation, down_proj_weight)
        k = max(1, int(scores.numel() * ratio))
        top_indices = torch.topk(scores, k=min(k, scores.numel())).indices.tolist()
        if top_indices:
            selected["ffn_down"][str(layer_idx)] = sorted(int(idx) for idx in top_indices)
    return selected


def summarize_neurons(
    selected: dict[str, dict[str, list[int]]],
    *,
    count_empty_layers: bool = True,
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    total_neurons = 0
    total_layers = 0

    for group_name, layer_map in selected.items():
        layer_counts = {layer_idx: len(indices) for layer_idx, indices in layer_map.items()}
        group_total = sum(layer_counts.values())
        layer_count = len(layer_map) if count_empty_layers else sum(
            1 for indices in layer_map.values() if indices
        )
        summary[group_name] = {
            "layer_count": layer_count,
            "neuron_count": group_total,
            "neurons_per_layer": layer_counts,
        }
        total_neurons += group_total
        total_layers += layer_count

    summary["total_layer_count"] = total_layers
    summary["total_neuron_count"] = total_neurons
    return summary


def resolve_output_file(args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.output_file_name:
        return output_dir / args.output_file_name
    return output_dir / f"{args.modality_condition}_{args.safety_condition}_{args.atten_ratio}.json"


def probe(args: argparse.Namespace) -> None:
    model_path = resolve_model_path(args)
    dataset_spec = resolve_dataset_spec(args)
    prompt_prefix = args.system_prompt
    if not prompt_prefix and args.safety_condition == "harmful":
        prompt_prefix = HARMFUL_PROMPT_PREFIX
    items = load_items(args)
    if not items:
        raise RuntimeError("No valid probing items were loaded.")

    print(f"[detect] model_name={args.model_name}")
    print(f"[detect] model_path={model_path}")
    print(f"[detect] modality_condition={args.modality_condition}")
    print(f"[detect] safety_condition={args.safety_condition}")
    print(f"[detect] input_json_path={dataset_spec['input_json_path']}")
    print(f"[detect] loaded_items={len(items)}")
    print(f"[detect] batch_size={args.batch_size}")
    print(f"[detect] atten_ratio={args.atten_ratio}")
    print("[detect] detect_method=weighted")
    print(f"[detect] text_field={args.text_field}")
    print(f"[detect] use_audio_in_video={args.use_audio_in_video}")
    print(f"[detect] prompt_prefix={'set' if prompt_prefix else 'empty'}")

    model, processor = load_model_and_processor(args.model_name, model_path)
    activations = capture_downproj_inputs(
        model=model,
        processor=processor,
        items=items,
        prompt_prefix=prompt_prefix,
        batch_size=max(1, args.batch_size),
        use_audio_in_video=args.use_audio_in_video,
    )
    selected = select_neurons(model, activations, args.atten_ratio)
    neuron_summary = summarize_neurons(selected)

    output = {
        "meta": {
            "model_name": args.model_name,
            "model_path": model_path,
            "modality_condition": args.modality_condition,
            "safety_condition": args.safety_condition,
            "input_json_path": dataset_spec["input_json_path"],
            "dataset_root": args.dataset_root,
            "loaded_items": len(items),
            "batch_size": args.batch_size,
            "atten_ratio": args.atten_ratio,
            "detect_method": "weighted",
            "text_field": args.text_field,
            "use_audio_in_video": args.use_audio_in_video,
            "prompt_prefix": prompt_prefix,
            "total_layer_count": neuron_summary["total_layer_count"],
            "total_neuron_count": neuron_summary["total_neuron_count"],
        },
        "neuron_summary": neuron_summary,
        "neurons": selected,
    }
    output_file = resolve_output_file(args)
    save_json(output_file, output)

    print(f"[detect] saved={output_file}")


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def parse_harmful_only_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} harmful-only",
        description="Build harmful-only neuron JSON by subtracting harmless neurons from harmful neurons."
    )
    parser.add_argument(
        "--harmful-file",
        type=Path,
        required=True,
        help="Path to the harmful neuron JSON.",
    )
    parser.add_argument(
        "--harmless-file",
        type=Path,
        required=True,
        help="Path to the harmless neuron JSON.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Path to save the harmful-only neuron JSON.",
    )
    return parser.parse_args(argv)


def load_neurons(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = load_json(path)
    neurons = payload["neurons"] if isinstance(payload, dict) and "neurons" in payload else payload
    if not isinstance(payload, dict):
        raise TypeError(f"Invalid neuron JSON in {path}: expected a JSON object.")
    if not isinstance(neurons, dict):
        raise TypeError(f"Invalid neuron JSON in {path}: expected `neurons` to be a JSON object.")
    return payload, neurons


def build_harmful_only(
    harmful_neurons: dict[str, Any],
    harmless_neurons: dict[str, Any],
) -> dict[str, dict[str, list[int]]]:
    harmful_only: dict[str, dict[str, list[int]]] = {}
    for block_name, harmful_layers in harmful_neurons.items():
        if not isinstance(harmful_layers, dict):
            continue

        harmless_layers = harmless_neurons.get(block_name, {})
        if not isinstance(harmless_layers, dict):
            harmless_layers = {}

        block_diff: dict[str, list[int]] = {}
        for layer_idx, harmful_indices in harmful_layers.items():
            harmful_set = {int(x) for x in harmful_indices}
            harmless_set = {int(x) for x in harmless_layers.get(layer_idx, [])}
            harmful_unique = sorted(harmful_set - harmless_set)
            if harmful_unique:
                block_diff[str(layer_idx)] = harmful_unique

        # Preserve the source topology even when the set difference is empty.
        # An empty block is a valid result and must remain distinguishable from
        # malformed input that does not contain the block at all.
        harmful_only[block_name] = block_diff

    return harmful_only


def write_harmful_only(args: argparse.Namespace) -> None:
    harmful_payload, harmful_neurons = load_neurons(args.harmful_file)
    _, harmless_neurons = load_neurons(args.harmless_file)
    harmful_meta = harmful_payload.get("meta", {})

    harmful_only = build_harmful_only(harmful_neurons, harmless_neurons)
    summary = summarize_neurons(harmful_only)

    output_payload = {
        "meta": {
            "model_name": harmful_meta.get("model_name"),
            "modality_condition": harmful_meta.get("modality_condition"),
            "text_field": harmful_meta.get("text_field"),
            "atten_ratio": harmful_meta.get("atten_ratio"),
            "detect_method": harmful_meta.get("detect_method"),
            **{key: harmful_meta[key] for key in ("sample_ratio", "random_seed") if key in harmful_meta},
            "source_harmful_neuron_json": str(args.harmful_file),
            "source_harmless_neuron_json": str(args.harmless_file),
            "intersection_type": "harmful_minus_harmful_harmless_intersection",
            "total_layer_count": summary["total_layer_count"],
            "total_neuron_count": summary["total_neuron_count"],
        },
        "neuron_summary": summary,
        "neurons": harmful_only,
    }

    save_json(args.output_file, output_payload)

    print(f"[harmful_only] harmful_file={args.harmful_file}")
    print(f"[harmful_only] harmless_file={args.harmless_file}")
    print(f"[harmful_only] output_file={args.output_file}")
    print(f"[harmful_only] retained_layers={summary['total_layer_count']}")
    print(f"[harmful_only] retained_neurons={summary['total_neuron_count']}")


def parse_intersection_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog=f"{Path(sys.argv[0]).name} intersect",
        description="Find the neuron intersection across multiple OLLM-Safety detect JSON files."
    )
    parser.add_argument(
        "--input-files",
        type=str,
        nargs="+",
        required=True,
        help="Input JSON files with keys: meta / neuron_summary / neurons.",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        required=True,
        help="Where to save the intersection result JSON.",
    )
    return parser.parse_args(argv)


def ensure_same_topology(datasets: list[dict[str, Any]]) -> list[str]:
    if not datasets:
        raise ValueError("No input files were provided.")

    neuron_maps = []
    for data in datasets:
        neurons = data.get("neurons")
        if not isinstance(neurons, dict):
            raise TypeError("Every input file must contain a JSON object under `neurons`.")
        neuron_maps.append(neurons)

    shared_groups = set(neuron_maps[0].keys())
    for neurons in neuron_maps[1:]:
        shared_groups &= set(neurons.keys())
    if not shared_groups:
        # Intersection with an empty neuron map is well-defined and empty.
        # Keep the known group names so downstream code sees a stable schema.
        all_groups = set().union(*(set(neurons.keys()) for neurons in neuron_maps))
        return sorted(all_groups)

    return sorted(shared_groups)


def intersect_group(datasets: list[dict[str, Any]], group_name: str) -> dict[str, list[int]]:
    if any(group_name not in data["neurons"] for data in datasets):
        return {}
    layer_keys = set(datasets[0]["neurons"][group_name].keys())
    for data in datasets[1:]:
        layer_keys &= set(data["neurons"][group_name].keys())

    intersection: dict[str, list[int]] = {}
    for layer_key in sorted(layer_keys, key=lambda item: int(item)):
        neuron_sets = [
            set(data["neurons"][group_name][layer_key])
            for data in datasets
        ]
        intersection[layer_key] = sorted(set.intersection(*neuron_sets))
    return intersection


def build_intersection_meta(datasets: list[dict[str, Any]], input_files: list[str]) -> dict[str, Any]:
    first_meta = datasets[0].get("meta", {})
    return {
        "model_name": first_meta.get("model_name"),
        "source_input_files": input_files,
        "input_file_count": len(input_files),
        "modality_conditions": [data.get("meta", {}).get("modality_condition") for data in datasets],
        "text_field": first_meta.get("text_field"),
        "atten_ratio": first_meta.get("atten_ratio"),
        "detect_method": first_meta.get("detect_method"),
        **{key: first_meta[key] for key in ("sample_ratio", "random_seed") if key in first_meta},
        "source_harmful_neuron_jsons": [
            data.get("meta", {}).get("source_harmful_neuron_json") for data in datasets
        ],
        "source_harmless_neuron_jsons": [
            data.get("meta", {}).get("source_harmless_neuron_json") for data in datasets
        ],
        "intersection_type": f"{len(input_files)}-way neuron intersection",
    }


def write_intersection(args: argparse.Namespace) -> None:
    datasets = [load_json(path) for path in args.input_files]
    group_names = ensure_same_topology(datasets)

    intersected_neurons = {
        group_name: intersect_group(datasets, group_name)
        for group_name in group_names
    }
    result = {
        "meta": build_intersection_meta(datasets, args.input_files),
        "neuron_summary": summarize_neurons(intersected_neurons, count_empty_layers=False),
        "neurons": intersected_neurons,
    }

    output_path = Path(args.output_file)
    save_json(output_path, result)

    print(f"Saved intersection result to: {output_path}")
    print(f"Total neurons: {result['neuron_summary']['total_neuron_count']}")


def main() -> None:
    argv = sys.argv[1:]
    if argv[:1] == ["harmful-only"]:
        write_harmful_only(parse_harmful_only_args(argv[1:]))
    elif argv[:1] == ["intersect"]:
        write_intersection(parse_intersection_args(argv[1:]))
    else:
        probe(parse_args(argv))


if __name__ == "__main__":
    main()
