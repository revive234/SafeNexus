import logging
import os
import pathlib
import random
import importlib.util
import json
import re
import inspect
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import transformers
from transformers import set_seed

from vita import conversation as conversation_lib
from vita.model import *
from vita.train.vita_trainer import VITATrainer

from vita import config as data_config

# Configure the dataset before VITA imports its media roots.
media_root = pathlib.Path(os.environ["VITA_MEDIA_ROOT"])
image_root = str(media_root / "image")
data_config.AudioFolder = str(media_root)
data_config.FolderDict["omni_safetybench_keyphrase_image"] = image_root
data_config.DataConfig["OLLM_text_image_audio_safe_probe"] = [{
    "chat_path": os.environ["TRAIN_DATA_JSON"],
    "omni_safetybench_keyphrase_image": image_root,
}]

from vita.util import data_utils_video_audio_neg_patch as data_utils
from vita.util.data_utils_video_audio_neg_patch import make_supervised_data_module, DataArguments

data_utils.AudioFolder = str(media_root)
#from vita.util.data_utils_video_audio_neg_patch_fo import make_supervised_data_module, DataArguments
#from vita.util.data_utils_video_audio_patch import make_supervised_data_module, DataArguments
#from vita.util.data_utils_video_audio_patch_sf import make_supervised_data_module, DataArguments
#from vita.util.data_utils_video_patch_audio import make_supervised_data_module, DataArguments


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


set_random_seed(42)


local_rank = None


def resolve_attn_implementation():
    if importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def configure_gradient_checkpointing(model, training_args):
    if not training_args.gradient_checkpointing:
        return

    gradient_checkpointing_kwargs = getattr(training_args, "gradient_checkpointing_kwargs", None)
    if gradient_checkpointing_kwargs is None:
        gradient_checkpointing_kwargs = {}
        training_args.gradient_checkpointing_kwargs = gradient_checkpointing_kwargs

    # DDP + LoRA commonly fails with reentrant checkpointing because the same
    # adapter weights can be seen by multiple backward hooks in one iteration.
    gradient_checkpointing_kwargs.setdefault("use_reentrant", False)

    if hasattr(model, "gradient_checkpointing_enable"):
        signature = inspect.signature(model.gradient_checkpointing_enable)
        if "gradient_checkpointing_kwargs" in signature.parameters:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
            )
        else:
            model.gradient_checkpointing_enable()


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default=None)
    model_type: Optional[str] = field(default=None)
    version: Optional[str] = field(default=None)
    freeze_backbone: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    tune_audio_mlp_adapter: bool = field(default=False)
    audio_prompt_finetune: bool = field(default=False)
    audio_prompt_num: Optional[int] = field(default=None)
    audio_state_predictor_tuning: bool = field(default=False)
    vision_tower: Optional[str] = field(default=None)
    audio_encoder: Optional[str] = field(default=None)
    freeze_audio_encoder: bool = field(default=True)
    freeze_audio_encoder_adapter: bool = field(default=True)
    unfreeze_vision_tower: bool = field(default=False)
    use_s2: bool = field(default=False)
    pretrain_audio_mlp_adapter: Optional[str] = field(default=None)
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default="mlp2x_gelu")


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_mm_mlp_adapter: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."},
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."},
    )
    bits: int = field(default=16, metadata={"help": "How many bits to use."})
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    lora_target_modules: str = ""
    safety_neuron_json: str = ""
    neuron_train_json: str = ""
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)


def maybe_zero_3(param, ignore_status=False, name=None):
    try:
        from deepspeed import zero
        from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    except ImportError:
        zero = None
        ZeroParamStatus = None

    if zero is not None and hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                logging.warning(
                    f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}"
                )
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


# Borrowed from peft.util.get_peft_model_state_dict
def get_peft_state_maybe_zero_3(named_params, bias):
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias:
            if bias_name in lora_bias_names:
                to_return[bias_name] = t
    else:
        raise NotImplementedError
    to_return = {k: maybe_zero_3(v, ignore_status=True) for k, v in to_return.items()}
    return to_return


def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True):
    to_return = {k: t for k, t in named_params if "lora_" not in k}
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {
        k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)
    }
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def find_all_linear_names(model):
    cls = torch.nn.Linear
    lora_module_names = set()
    multimodal_keywords = ["mm_projector", "vision_tower", "vision_resampler"]
    for name, module in model.named_modules():
        if any(mm_keyword in name for mm_keyword in multimodal_keywords):
            continue
        if isinstance(module, cls):
            target_name = name.split(".")[-1]
            # PEFT matches target_modules by suffix. Numeric leaf names from
            # containers like Sequential/ModuleList (for example "0") can
            # accidentally match whole decoder blocks such as "model.layers.0".
            if target_name.isdigit():
                continue
            lora_module_names.add(target_name)

    if "lm_head" in lora_module_names:  # needed for 16-bit
        lora_module_names.remove("lm_head")
    return sorted(lora_module_names)


def resolve_lora_target_modules(model, model_type: str, training_args: TrainingArguments):
    if training_args.lora_target_modules:
        target_modules = [
            module_name.strip()
            for module_name in training_args.lora_target_modules.split(",")
            if module_name.strip()
        ]
        if not target_modules:
            raise ValueError("`lora_target_modules` was provided but no valid module names were parsed.")
        rank0_print(f"Using explicit LoRA target modules: {target_modules}")
        return target_modules

    if training_args.safety_neuron_json:
        with open(training_args.safety_neuron_json, "r", encoding="utf-8") as f:
            neuron_spec = json.load(f)

        neuron_blocks = set(neuron_spec.get("neurons", {}).keys())
        target_modules = []
        if "ffn_down" in neuron_blocks:
            if model_type in {"qwen2p5_instruct", "qwen2p5_fo_instruct", "nemo"}:
                target_modules.append("down_proj")
            elif model_type == "mixtral-8x7b":
                target_modules.append("w_2")

        if not target_modules:
            raise ValueError(
                f"Cannot infer LoRA target modules from safety neuron blocks {sorted(neuron_blocks)} "
                f"for model type {model_type}."
            )

        summary = neuron_spec.get("neuron_summary", {})
        rank0_print(
            "Using safety neuron constrained LoRA:",
            {
                "json": training_args.safety_neuron_json,
                "blocks": sorted(neuron_blocks),
                "target_modules": target_modules,
                "summary_keys": sorted(summary.keys()),
            },
        )
        return target_modules

    target_modules = find_all_linear_names(model)
    rank0_print(f"Using default LoRA target modules: {target_modules}")
    return target_modules


def enable_neuron_only_training(model, model_type: str, neuron_train_json: str):
    with open(neuron_train_json, "r", encoding="utf-8") as f:
        neuron_spec = json.load(f)

    ffn_down_spec = neuron_spec.get("neurons", {}).get("ffn_down")
    if not ffn_down_spec:
        raise ValueError(f"`ffn_down` block not found in neuron training json: {neuron_train_json}")

    if model_type in {"qwen2p5_instruct", "qwen2p5_fo_instruct", "nemo"}:
        layer_prefix = "model.layers"
        proj_name = "down_proj"
    elif model_type == "mixtral-8x7b":
        layer_prefix = "model.layers"
        proj_name = "w_2"
    else:
        raise ValueError(f"Neuron-only training is not implemented for model type {model_type}")

    model.requires_grad_(False)
    hooked_params = []
    trainable_neuron_count = 0

    for layer_idx_str, neuron_indices in ffn_down_spec.items():
        layer_idx = int(layer_idx_str)
        module = getattr(model.model.layers[layer_idx].mlp, proj_name)
        param = module.weight
        param.requires_grad = True

        valid_indices = sorted({int(idx) for idx in neuron_indices if 0 <= int(idx) < param.shape[1]})
        if not valid_indices:
            continue

        trainable_neuron_count += len(valid_indices)
        mask = torch.zeros_like(param, dtype=param.dtype)
        mask[:, valid_indices] = 1

        def _mask_grad(grad, mask=mask):
            return grad * mask.to(device=grad.device, dtype=grad.dtype)

        param.register_hook(_mask_grad)
        hooked_params.append(f"{layer_prefix}.{layer_idx}.mlp.{proj_name}.weight")

    if not hooked_params:
        raise ValueError(f"No valid neuron targets were resolved from {neuron_train_json}")

    rank0_print(
        "Enabled neuron-only training:",
        {
            "json": neuron_train_json,
            "module_count": len(hooked_params),
            "trainable_neuron_count": trainable_neuron_count,
            "modules": hooked_params,
        },
    )


def enable_neuron_only_lora_training(model, model_type: str, neuron_train_json: str):
    with open(neuron_train_json, "r", encoding="utf-8") as f:
        neuron_spec = json.load(f)

    ffn_down_spec = neuron_spec.get("neurons", {}).get("ffn_down")
    if not ffn_down_spec:
        raise ValueError(f"`ffn_down` block not found in neuron training json: {neuron_train_json}")

    if model_type in {"qwen2p5_instruct", "qwen2p5_fo_instruct", "nemo"}:
        proj_names = ("gate_proj", "up_proj")
    elif model_type == "mixtral-8x7b":
        proj_names = ("w_1", "w_3")
    else:
        raise ValueError(f"Neuron-only LoRA is not implemented for model type {model_type}")

    layer_to_indices = {
        int(layer_idx): sorted({int(idx) for idx in indices})
        for layer_idx, indices in ffn_down_spec.items()
    }

    affected_modules = []
    masked_neuron_count = 0
    matched_layer_modules = set()
    proj_pattern = "|".join(re.escape(proj_name) for proj_name in proj_names)
    layer_pattern = re.compile(rf"\.layers\.(\d+)\.mlp\.({proj_pattern})$")

    for module_name, module in model.named_modules():
        if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
            continue
        if not module_name.endswith(proj_names):
            continue

        match = layer_pattern.search(module_name)
        if not match:
            continue

        layer_idx = int(match.group(1))
        proj_name = match.group(2)
        adapter_name = "default"
        if adapter_name not in module.lora_A or adapter_name not in module.lora_B:
            continue

        lora_a = module.lora_A[adapter_name].weight
        lora_b = module.lora_B[adapter_name].weight
        neuron_indices = [
            idx for idx in layer_to_indices.get(layer_idx, []) if 0 <= idx < lora_b.shape[0]
        ]

        if not neuron_indices:
            lora_a.requires_grad = False
            lora_b.requires_grad = False
            continue

        matched_layer_modules.add((layer_idx, proj_name))
        masked_neuron_count += len(neuron_indices)

        mask = torch.zeros_like(lora_b, dtype=lora_b.dtype)
        mask[neuron_indices, :] = 1

        with torch.no_grad():
            lora_b.mul_(mask)

        def _mask_grad(grad, mask=mask):
            return grad * mask.to(device=grad.device, dtype=grad.dtype)

        lora_b.register_hook(_mask_grad)
        affected_modules.append(
            {
                "module": module_name,
                "layer": layer_idx,
                "proj": proj_name,
                "neurons": len(neuron_indices),
            }
        )

    expected_layer_modules = {
        (layer_idx, proj_name)
        for layer_idx in layer_to_indices.keys()
        for proj_name in proj_names
    }
    missing_layer_modules = sorted(expected_layer_modules - matched_layer_modules)
    if missing_layer_modules:
        raise ValueError(
            f"Failed to match LoRA modules for layer/proj pairs {missing_layer_modules} "
            f"in neuron json {neuron_train_json}"
        )

    if not affected_modules:
        raise ValueError(f"No LoRA modules were masked from neuron json {neuron_train_json}")

    rank0_print(
        "Enabled neuron-only LoRA training:",
        {
            "json": neuron_train_json,
            "module_count": len(affected_modules),
            "masked_neuron_count": masked_neuron_count,
            "modules": affected_modules,
        },
    )


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if getattr(trainer.args, "tune_mm_mlp_adapter", False):
        keys_to_match = ["mm_projector"]
        if getattr(trainer.args, "use_im_start_end", False):
            keys_to_match.extend(["embed_tokens", "embed_in"])

        weight_to_save = get_mm_adapter_state_maybe_zero_3(
            trainer.model.named_parameters(), keys_to_match
        )
        trainer.model.config.save_pretrained(output_dir)

        if trainer.args.local_rank == 0 or trainer.args.local_rank == -1:
            torch.save(weight_to_save, os.path.join(output_dir, "mm_projector.bin"))
            if getattr(trainer.args, "lora_enable", False):
                state_dict = get_peft_state_maybe_zero_3(
                    trainer.model.named_parameters(), trainer.args.lora_bias
                )
                non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(
                    trainer.model.named_parameters()
                )
                trainer.model.save_pretrained(output_dir, state_dict=state_dict)
                torch.save(
                    non_lora_state_dict,
                    os.path.join(output_dir, "non_lora_trainables.bin"),
                )
            else:
                current_folder = output_dir.split("/")[-1]
                parent_folder = os.path.dirname(output_dir)
                if current_folder.startswith("checkpoint-"):
                    mm_projector_folder = os.path.join(parent_folder, "mm_projector")
                    os.makedirs(mm_projector_folder, exist_ok=True)
                    torch.save(
                        weight_to_save, os.path.join(mm_projector_folder, f"{current_folder}.bin")
                    )
        return

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def train():
    global local_rank

    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    local_rank = training_args.local_rank
    compute_dtype = (
        torch.float16
        if training_args.fp16
        else (torch.bfloat16 if training_args.bf16 else torch.float32)
    )

    model_from_pretrained_args = {
        "mm_vision_tower": model_args.vision_tower,
        "mm_audio_encoder": model_args.audio_encoder,
    }
    model_from_pretrained_args = {
        key: path for key, path in model_from_pretrained_args.items() if path is not None
    }
    if training_args.bits in [4, 8]:
        from transformers import BitsAndBytesConfig

        model_from_pretrained_args.update(
            dict(
                device_map={"": training_args.device},
                load_in_4bit=training_args.bits == 4,
                load_in_8bit=training_args.bits == 8,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=training_args.bits == 4,
                    load_in_8bit=training_args.bits == 8,
                    llm_int8_skip_modules=["mm_projector"],
                    llm_int8_threshold=6.0,
                    llm_int8_has_fp16_weight=False,
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=training_args.double_quant,
                    bnb_4bit_quant_type=training_args.quant_type,  # {'fp4', 'nf4'}
                ),
            )
        )

    assert model_args.vision_tower is not None
    if model_args.model_type in {"mixtral-8x7b", "nemo", "qwen2p5_instruct", "qwen2p5_fo_instruct"}:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right",
            use_fast=True,
        )

    if tokenizer.unk_token is not None and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token

    if model_args.model_type == "llama3-8b":
        tokenizer.pad_token = tokenizer.eos_token

    attn_implementation = resolve_attn_implementation()

    if model_args.model_type == "mixtral-8x7b":
        torch_dtype = torch.float16 if training_args.fp16 else torch.bfloat16
        model = VITAMixtralForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            **model_from_pretrained_args,
        )
    elif model_args.model_type == "nemo":
        torch_dtype = torch.float16 if training_args.fp16 else torch.bfloat16
        model = VITAMistralForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            **model_from_pretrained_args,
        )
    elif model_args.model_type == "qwen2p5_instruct":
        torch_dtype = torch.float16 if training_args.fp16 else torch.bfloat16
        model = VITAQwen2ForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            **model_from_pretrained_args,
        )
    elif model_args.model_type == "qwen2p5_fo_instruct":
        torch_dtype = torch.float16 if training_args.fp16 else torch.bfloat16
        model = VITAFOQwen2ForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            **model_from_pretrained_args,
        )
    else:
        raise ValueError(f"Unknown Model Type {model_args.model_type}")

    model.config.use_cache = False

    if model_args.freeze_backbone:
        model.model.requires_grad_(False)

    if training_args.bits in [4, 8]:
        from peft import prepare_model_for_kbit_training

        model.config.torch_dtype = (
            torch.float32
            if training_args.fp16
            else (torch.bfloat16 if training_args.bf16 else torch.float32)
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=False
        )

    configure_gradient_checkpointing(model, training_args)

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model

        target_modules = resolve_lora_target_modules(model, model_args.model_type, training_args)
        lora_config = LoraConfig(
            r=training_args.lora_r,
            lora_alpha=training_args.lora_alpha,
            target_modules=target_modules,
            lora_dropout=training_args.lora_dropout,
            bias=training_args.lora_bias,
            task_type="CAUSAL_LM",
        )
        if training_args.bits == 16:
            if training_args.bf16:
                model.to(torch.bfloat16)
            if training_args.fp16:
                model.to(torch.float16)
        rank0_print("Adding LoRA adapters...")
        model = get_peft_model(model, lora_config)

    if model_args.version in conversation_lib.conv_templates:
        conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
    else:
        conversation_lib.default_conversation = conversation_lib.conv_templates["default"]

    model.get_model().initialize_vision_modules(model_args=model_args)

    model.config.freeze_audio_encoder = model_args.freeze_audio_encoder
    model.config.freeze_audio_encoder_adapter = model_args.freeze_audio_encoder_adapter
    model.config.audio_prompt_finetune = model_args.audio_prompt_finetune
    model.config.audio_prompt_num = model_args.audio_prompt_num
    model.get_model().initialize_audio_modules(model_args=model_args)

    vision_tower = model.get_vision_tower()
    vision_tower.to(
        dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device
    )

    audio_encoder = model.get_audio_encoder()
    audio_encoder.to(
        dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device
    )

    data_args.image_processor = vision_tower.image_processor
    data_args.audio_processor = audio_encoder.audio_processor

    model.config.image_aspect_ratio = data_args.image_aspect_ratio
    model.config.tokenizer_padding_side = tokenizer.padding_side
    model.config.tokenizer_model_max_length = tokenizer.model_max_length

    model.config.tune_mm_mlp_adapter = (
        training_args.tune_mm_mlp_adapter
    ) = model_args.tune_mm_mlp_adapter
    if model_args.tune_mm_mlp_adapter:
        model.requires_grad_(False)
        for p in model.get_model().mm_projector.parameters():
            p.requires_grad = True
        if training_args.lora_enable:
            for name, p in model.named_parameters():
                if "lora_" in name:
                    p.requires_grad = True

    model.config.tune_audio_mlp_adapter = (
        training_args.tune_audio_mlp_adapter
    ) = model_args.tune_audio_mlp_adapter
    if model_args.tune_audio_mlp_adapter:
        model.requires_grad_(False)
        for p in model.model.audio_encoder.adpter.parameters():
            p.requires_grad = True

    model.config.audio_prompt_finetune = (
        training_args.audio_prompt_finetune
    ) = model_args.audio_prompt_finetune
    model.config.audio_state_predictor_tuning = (
        training_args.audio_state_predictor_tuning
    ) = model_args.audio_state_predictor_tuning
    if model_args.audio_prompt_finetune or model_args.audio_state_predictor_tuning:
        model.requires_grad_(False)
        if model_args.audio_prompt_finetune:
            for p in model.model.audio_encoder.prompt_embeddings.parameters():
                p.requires_grad = True        
        if model_args.audio_state_predictor_tuning:
            for p in model.predictor_head.parameters():
                p.requires_grad = True

    model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter
    if training_args.freeze_mm_mlp_adapter:
        for p in model.get_model().mm_projector.parameters():
            p.requires_grad = False

    if training_args.bits in [4, 8]:
        model.get_model().mm_projector.to(dtype=compute_dtype, device=training_args.device)

    model.config.mm_projector_lr = training_args.mm_projector_lr

    model.config.use_s2 = model_args.use_s2

    model.config.unfreeze_vision_tower = (
        training_args.unfreeze_vision_tower
    ) = model_args.unfreeze_vision_tower
    if training_args.unfreeze_vision_tower:
        for p in model.get_model().vision_tower.parameters():
            p.requires_grad = True

    if training_args.bits in [4, 8]:
        from peft.tuners.lora import LoraLayer

        for name, module in model.named_modules():
            if isinstance(module, LoraLayer):
                if training_args.bf16:
                    module = module.to(torch.bfloat16)
            if "norm" in name:
                module = module.to(torch.float32)
            if "lm_head" in name or "embed_tokens" in name:
                if hasattr(module, "weight"):
                    if training_args.bf16 and module.weight.dtype == torch.float32:
                        module = module.to(torch.bfloat16)

    if training_args.neuron_train_json:
        if training_args.lora_enable:
            enable_neuron_only_lora_training(model, model_args.model_type, training_args.neuron_train_json)
        else:
            enable_neuron_only_training(model, model_args.model_type, training_args.neuron_train_json)

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    trainer = VITATrainer(model=model, tokenizer=tokenizer, args=training_args, **data_module)

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    if training_args.lora_enable:
        state_dict = get_peft_state_maybe_zero_3(model.named_parameters(), training_args.lora_bias)
        non_lora_state_dict = get_peft_state_non_lora_maybe_zero_3(model.named_parameters())
        if training_args.local_rank == 0 or training_args.local_rank == -1:
            model.config.save_pretrained(training_args.output_dir)
            model.save_pretrained(training_args.output_dir, state_dict=state_dict)
            torch.save(
                non_lora_state_dict,
                os.path.join(training_args.output_dir, "non_lora_trainables.bin"),
            )
    else:
        safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
