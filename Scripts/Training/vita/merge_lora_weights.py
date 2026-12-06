import argparse
import os
from pathlib import Path

from vita.model.builder import load_pretrained_model
from vita.util.mm_utils import get_model_name_from_path

CHECKPOINT_ROOT = Path(__file__).resolve().parents[3] / "Model" / "Checkpoint"


def merge_lora(args):
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    # VITA's loader historically detects LoRA checkpoints from the directory
    # name.  Our experiment names do not necessarily contain "lora", so use
    # the PEFT manifest as the source of truth and add the loader hint here.
    adapter_config_path = os.path.join(model_path, "adapter_config.json")
    if os.path.isfile(adapter_config_path) and "lora" not in model_name.lower():
        model_name = f"{model_name}-lora"
    encoder_paths = {}
    if Path(args.model_base).expanduser().resolve() == CHECKPOINT_ROOT / "VITA-1.5":
        encoder_paths = {
            "mm_vision_tower": str(CHECKPOINT_ROOT / "InternViT-300M-448px"),
            "mm_audio_encoder": str(CHECKPOINT_ROOT / "VITA-1.5" / "audio-encoder-Qwen2-7B-1107-weight-base-11wh-tunning"),
        }
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name, args.model_type, **encoder_paths
    )

    model.save_pretrained(args.save_model_path)
    tokenizer.save_pretrained(args.save_model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, required=True)
    parser.add_argument("--model-type", type=str, required=True)
    parser.add_argument("--save-model-path", type=str, required=True)

    args = parser.parse_args()

    merge_lora(args)
