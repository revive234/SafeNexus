import json
import re
from types import MethodType
from pathlib import Path

import torch
import torch.nn.functional as F

from ...extras import logging


logger = logging.get_logger(__name__)


def _is_visual_module(module_name: str) -> bool:
    return module_name.startswith("visual.") or ".visual." in module_name


def _extract_layer_id(module_name: str) -> int | None:
    patterns = [
        r"(?:^|\.)layers\.(\d+)\.",
        r"(?:^|\.)h\.(\d+)\.",
        r"(?:^|\.)blocks\.(\d+)\.",
    ]
    for pattern in patterns:
        match = re.search(pattern, module_name)
        if match is not None:
            return int(match.group(1))

    return None


def _safe_buffer_name(adapter_name: str) -> str:
    normalized = re.sub(r"\W+", "_", adapter_name)
    return f"_lf_neuron_mask_{normalized}"


def _load_layer_to_neurons(mask_file: str, mask_key: str) -> dict[int, list[int]]:
    path = Path(mask_file)
    data = json.loads(path.read_text())
    neuron_block = data.get("neurons", {}).get(mask_key)
    if not isinstance(neuron_block, dict) or not neuron_block:
        raise ValueError(f"`neurons.{mask_key}` is missing or empty in neuron mask file: {mask_file}")

    return {int(layer_id): sorted(set(int(idx) for idx in neuron_ids)) for layer_id, neuron_ids in neuron_block.items()}


def _build_input_mask(module_name: str, layer_id: int, neuron_ids: list[int], input_dim: int, dtype, device) -> torch.Tensor:
    invalid_ids = [idx for idx in neuron_ids if idx < 0 or idx >= input_dim]
    if invalid_ids:
        raise ValueError(
            f"Neuron ids out of range for module {module_name} (layer {layer_id}, input_dim={input_dim}): "
            f"{invalid_ids[:10]}"
        )

    mask = torch.zeros(input_dim, dtype=dtype, device=device)
    mask[neuron_ids] = 1.0
    return mask


def _build_output_mask(module_name: str, layer_id: int, neuron_ids: list[int], output_dim: int, dtype, device) -> torch.Tensor:
    invalid_ids = [idx for idx in neuron_ids if idx < 0 or idx >= output_dim]
    if invalid_ids:
        raise ValueError(
            f"Neuron ids out of range for module {module_name} (layer {layer_id}, output_dim={output_dim}): "
            f"{invalid_ids[:10]}"
        )

    mask = torch.zeros(output_dim, dtype=dtype, device=device)
    mask[neuron_ids] = 1.0
    return mask


def _split_mask_items(value: str, default: str) -> list[str]:
    items = [item.strip() for item in (value or default).split(",")]
    return [item for item in items if item]


def _resolve_mask_targets(mask_key: str, target_suffix: str) -> list[tuple[str, str]]:
    mask_keys = _split_mask_items(mask_key, "ffn_down")
    target_suffixes = _split_mask_items(target_suffix, "down_proj")
    if len(mask_keys) == 1 and len(target_suffixes) > 1:
        mask_keys = mask_keys * len(target_suffixes)

    if len(mask_keys) != len(target_suffixes):
        raise ValueError(
            "`neuron_mask_key` and `neuron_mask_target` must contain the same number of comma-separated items, "
            f"got {len(mask_keys)} and {len(target_suffixes)}."
        )

    return list(zip(mask_keys, target_suffixes))


def _get_lora_mask_axis(module_name: str, target_suffix: str) -> str:
    if target_suffix == "down_proj":
        return "input"
    if target_suffix in {"up_proj", "gate_proj"}:
        return "output"

    raise ValueError(
        f"Unsupported LoRA neuron mask target '{target_suffix}' for module {module_name}. "
        "Expected one of: down_proj, up_proj, gate_proj."
    )


def _merge_sparse_delta_weight(module) -> torch.Tensor:
    weight = module.weight.detach().clone()
    delta = getattr(module, "_lf_sparse_delta", None)
    neuron_indices = getattr(module, "_lf_sparse_neuron_indices", None)
    sparse_axis = getattr(module, "_lf_sparse_axis", None)
    if delta is None or neuron_indices is None or sparse_axis is None:
        return weight

    delta_to_merge = delta.detach().to(weight.dtype)
    if sparse_axis == "output":
        weight.index_add_(0, neuron_indices, delta_to_merge)
    elif sparse_axis == "input":
        weight.index_add_(1, neuron_indices, delta_to_merge)
    else:
        raise ValueError(f"Unknown sparse axis: {sparse_axis}")

    return weight


def _sparse_state_dict_hook(module, state_dict, prefix, local_metadata):
    weight_key = prefix + "weight"
    if weight_key in state_dict:
        state_dict[weight_key] = _merge_sparse_delta_weight(module)

    state_dict.pop(prefix + "_lf_sparse_delta", None)
    state_dict.pop(prefix + "_lf_sparse_neuron_indices", None)
    return state_dict


def _sparse_linear_forward(self, input: torch.Tensor) -> torch.Tensor:
    output = F.linear(input, self.weight, self.bias)
    delta = self._lf_sparse_delta
    neuron_indices = self._lf_sparse_neuron_indices
    sparse_axis = self._lf_sparse_axis

    if sparse_axis == "output":
        sparse_output = F.linear(input, delta, None)
        delta_output = torch.zeros_like(output)
        delta_output.index_copy_(-1, neuron_indices, sparse_output)
        return output + delta_output

    if sparse_axis == "input":
        sparse_input = input.index_select(-1, neuron_indices)
        return output + F.linear(sparse_input, delta, None)

    raise ValueError(f"Unknown sparse axis: {sparse_axis}")


def _register_sparse_delta(module_name: str, module, neuron_ids: list[int], sparse_axis: str) -> tuple[int, int]:
    weight = getattr(module, "weight", None)
    if weight is None or weight.ndim != 2:
        raise ValueError(f"Sparse full neuron tuning only supports 2D linear weights, got module: {module_name}")

    if hasattr(module, "_lf_sparse_delta"):
        raise ValueError(f"Sparse full neuron tuning has already been applied to module: {module_name}")

    neuron_indices = torch.tensor(neuron_ids, dtype=torch.long, device=weight.device)
    if sparse_axis == "output":
        delta_shape = (len(neuron_ids), weight.shape[1])
        kept_dim = weight.shape[0]
    elif sparse_axis == "input":
        delta_shape = (weight.shape[0], len(neuron_ids))
        kept_dim = weight.shape[1]
    else:
        raise ValueError(f"Unknown sparse axis: {sparse_axis}")

    module.weight.requires_grad_(False)
    delta = torch.nn.Parameter(torch.zeros(delta_shape, dtype=weight.dtype, device=weight.device))
    module.register_parameter("_lf_sparse_delta", delta)
    module.register_buffer("_lf_sparse_neuron_indices", neuron_indices, persistent=False)
    module._lf_sparse_axis = sparse_axis
    module.forward = MethodType(_sparse_linear_forward, module)
    module._register_state_dict_hook(_sparse_state_dict_hook)
    return delta.numel(), kept_dim


def apply_neuron_mask_to_lora(model, finetuning_args) -> None:
    mask_file = getattr(finetuning_args, "neuron_mask_file", None)
    if not mask_file:
        return

    mask_key = getattr(finetuning_args, "neuron_mask_key", "ffn_down")
    target_suffix = getattr(finetuning_args, "neuron_mask_target", "down_proj")
    target_configs = [
        (current_mask_key, current_target_suffix, _load_layer_to_neurons(mask_file, current_mask_key))
        for current_mask_key, current_target_suffix in _resolve_mask_targets(mask_key, target_suffix)
    ]

    matched_modules = 0
    masked_adapters = 0
    total_masked_neurons = 0

    for current_mask_key, current_target_suffix, layer_to_neurons in target_configs:
        for module_name, module in model.named_modules():
            if not module_name.endswith(current_target_suffix):
                continue

            if _is_visual_module(module_name):
                continue

            if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
                continue

            layer_id = _extract_layer_id(module_name)
            if layer_id is None:
                logger.warning_rank0(f"Freeze LoRA module without recognizable layer id: {module_name}")

            neuron_ids = layer_to_neurons.get(layer_id) if layer_id is not None else None
            if not neuron_ids:
                module.lora_A.requires_grad_(False)
                module.lora_B.requires_grad_(False)
                continue

            matched_modules += 1
            total_masked_neurons += len(neuron_ids)
            sparse_axis = _get_lora_mask_axis(module_name, current_target_suffix)

            for adapter_name, lora_A in module.lora_A.items():
                lora_B = module.lora_B[adapter_name]
                buffer_name = _safe_buffer_name(f"{adapter_name}_{current_target_suffix}")

                if sparse_axis == "input":
                    mask = _build_input_mask(
                        module_name, layer_id, neuron_ids, lora_A.weight.shape[1], lora_A.weight.dtype, lora_A.weight.device
                    ).view(1, -1)
                    if buffer_name in module._buffers:
                        module._buffers[buffer_name] = mask
                    else:
                        module.register_buffer(buffer_name, mask, persistent=False)

                    lora_A.weight.data.mul_(mask)
                    lora_A.weight.register_hook(
                        lambda grad, buffer_name=buffer_name, owner=module: grad * owner.get_buffer(buffer_name)
                    )
                else:
                    mask = _build_output_mask(
                        module_name, layer_id, neuron_ids, lora_B.weight.shape[0], lora_B.weight.dtype, lora_B.weight.device
                    ).view(-1, 1)
                    if buffer_name in module._buffers:
                        module._buffers[buffer_name] = mask
                    else:
                        module.register_buffer(buffer_name, mask, persistent=False)

                    lora_B.weight.data.mul_(mask)
                    lora_B.weight.register_hook(
                        lambda grad, buffer_name=buffer_name, owner=module: grad * owner.get_buffer(buffer_name)
                    )

                masked_adapters += 1

                kept_dim = lora_A.weight.shape[1] if sparse_axis == "input" else lora_B.weight.shape[0]
                logger.info_rank0(
                    f"Applied neuron mask to {module_name} adapter={adapter_name} layer={layer_id} "
                    f"mask_key={current_mask_key} axis={sparse_axis} kept={len(neuron_ids)}/{kept_dim}"
                )

    if matched_modules == 0:
        raise ValueError(
            f"No LoRA modules matched neuron mask target '{target_suffix}' from file {mask_file}. "
            "Check `lora_target`, `neuron_mask_target`, and model module names."
        )

    logger.info_rank0(
        f"Applied neuron-level masking from {mask_file} to {matched_modules} module(s), "
        f"{masked_adapters} adapter slice(s), total listed neurons={total_masked_neurons}."
    )


def apply_neuron_mask_to_full(model, finetuning_args) -> None:
    mask_file = getattr(finetuning_args, "neuron_mask_file", None)
    if not mask_file:
        return

    mask_key = getattr(finetuning_args, "neuron_mask_key", "ffn_down")
    target_suffix = getattr(finetuning_args, "neuron_mask_target", "down_proj")
    target_configs = [
        (current_mask_key, current_target_suffix, _load_layer_to_neurons(mask_file, current_mask_key))
        for current_mask_key, current_target_suffix in _resolve_mask_targets(mask_key, target_suffix)
    ]

    for _, param in model.named_parameters():
        param.requires_grad_(False)

    matched_modules = 0
    masked_params = 0
    total_masked_neurons = 0

    for current_mask_key, current_target_suffix, layer_to_neurons in target_configs:
        for module_name, module in model.named_modules():
            if not module_name.endswith(current_target_suffix):
                continue

            if _is_visual_module(module_name):
                continue

            weight = getattr(module, "weight", None)
            if weight is None:
                continue

            layer_id = _extract_layer_id(module_name)
            if layer_id is None:
                logger.warning_rank0(f"Skip neuron masking for module without recognizable layer id: {module_name}")
                continue

            neuron_ids = layer_to_neurons.get(layer_id)
            if not neuron_ids:
                continue

            if current_target_suffix in {"up_proj", "gate_proj"}:
                _build_input_mask(module_name, layer_id, neuron_ids, weight.shape[0], weight.dtype, weight.device)
                sparse_axis = "output"
            else:
                _build_input_mask(module_name, layer_id, neuron_ids, weight.shape[1], weight.dtype, weight.device)
                sparse_axis = "input"

            trainable_param_count, kept_dim = _register_sparse_delta(module_name, module, neuron_ids, sparse_axis)

            matched_modules += 1
            masked_params += trainable_param_count
            total_masked_neurons += len(neuron_ids)

            logger.info_rank0(
                f"Applied sparse full-parameter neuron mask to {module_name} layer={layer_id} "
                f"mask_key={current_mask_key} kept={len(neuron_ids)}/{kept_dim} "
                f"trainable_params={trainable_param_count}"
            )

    if matched_modules == 0:
        raise ValueError(
            f"No full-parameter modules matched neuron mask target '{target_suffix}' from file {mask_file}. "
            "Check `neuron_mask_target` and model module names."
        )

    logger.info_rank0(
        f"Applied sparse full-parameter neuron masking from {mask_file} to {matched_modules} module(s), "
        f"trainable parameters={masked_params}, total listed neurons={total_masked_neurons}."
    )
    logger.warning_rank0(
        "Sparse full neuron tuning exports merged standard weights in state_dict; "
        "resume_from_checkpoint for this mode is not guaranteed."
    )
