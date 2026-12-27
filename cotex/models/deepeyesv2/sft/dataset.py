from __future__ import annotations

import base64
import io
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from safetensors.torch import load_file as load_safetensors
from torch.utils.data import Dataset


TARGET_MODULES = r"model\.language_model\.layers\.\d+\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def decode_image(value: str) -> Image.Image:
    value = str(value)
    if value.startswith("file://"):
        return Image.open(value[len("file://") :]).convert("RGB")
    try:
        is_file = Path(value).is_file()
    except OSError as exc:
        if exc.errno != 36:  # Long base64 payload, not a filesystem path.
            raise
        is_file = False
    if is_file:
        return Image.open(value).convert("RGB")
    return Image.open(io.BytesIO(base64.b64decode(value))).convert("RGB")


def structured_messages(messages, images):
    image_iter = iter(images)
    result = []
    for message in messages:
        content = str(message.get("content", ""))
        pieces = []
        chunks = content.split("<image>")
        for index, chunk in enumerate(chunks):
            if index:
                pieces.append({"type": "image", "image": next(image_iter)})
            if chunk:
                pieces.append({"type": "text", "text": chunk})
        result.append({"role": message["role"], "content": pieces})
    try:
        next(image_iter)
        raise ValueError("More embedded images than <image> markers")
    except StopIteration:
        return result


def assistant_labels(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    """Label content inside every Qwen assistant turn, after vision expansion."""
    start = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    ids = input_ids.tolist()
    labels = torch.full_like(input_ids, -100)
    cursor = 0
    turns = 0
    while cursor <= len(ids) - len(start):
        if ids[cursor : cursor + len(start)] != start:
            cursor += 1
            continue
        content_start = cursor + len(start)
        try:
            content_end = ids.index(end_id, content_start)
        except ValueError as exc:
            raise ValueError("Assistant turn has no <|im_end|>") from exc
        labels[content_start : content_end + 1] = input_ids[content_start : content_end + 1]
        turns += 1
        cursor = content_end + 1
    if turns == 0 or int((labels != -100).sum()) == 0:
        raise ValueError("No assistant tokens found in rendered trajectory")
    return labels


class ToolSFTDataset(Dataset):
    def __init__(self, path: str, processor, max_length: int):
        self.frame = pd.read_parquet(path)
        self.processor = processor
        self.max_length = max_length

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        messages = (
            json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
        )
        images = [decode_image(value) for value in row["images"]]
        chat = structured_messages(messages, images)
        encoded = self.processor.apply_chat_template(
            chat,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )
        encoded = {
            key: value.squeeze(0) if key in {"input_ids", "attention_mask"} else value
            for key, value in encoded.items()
        }
        if encoded["input_ids"].numel() > self.max_length:
            raise ValueError(
                f"row {index} has {encoded['input_ids'].numel()} tokens, exceeding --max-length={self.max_length}; "
                "silent truncation is intentionally disabled"
            )
        encoded["labels"] = assistant_labels(encoded["input_ids"], self.processor.tokenizer)
        encoded["row_index"] = torch.tensor(index)
        return encoded


def single_item_collate(items):
    if len(items) != 1:
        raise ValueError("This multimodal trainer currently requires per-rank batch size 1")
    item = items[0]
    result = {}
    for key, value in item.items():
        if key in {"input_ids", "attention_mask", "labels"}:
            result[key] = value.unsqueeze(0)
        else:
            result[key] = value
    return result


def lora_named_parameters(model):
    values = [
        (name, param)
        for name, param in model.named_parameters()
        if param.requires_grad and "lora_" in name
    ]
    if not values:
        raise RuntimeError("No trainable LoRA parameters found")
    return values


def load_initial_lora_weights(model, adapter_path: str, expected_rank: int, expected_alpha: int):
    """Load a saved PEFT adapter without PEFT's version-sensitive TP loader."""
    root = Path(adapter_path)
    config = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    if int(config["r"]) != expected_rank or int(config["lora_alpha"]) != expected_alpha:
        raise ValueError(
            f"Initial adapter has rank/alpha {config['r']}/{config['lora_alpha']}, "
            f"but requested {expected_rank}/{expected_alpha}"
        )
    source = load_safetensors(root / "adapter_model.safetensors", device="cpu")
    target = dict(model.named_parameters())
    loaded = set()
    with torch.no_grad():
        for source_name, value in source.items():
            target_name = source_name
            target_name = target_name.replace(".lora_A.weight", ".lora_A.default.weight")
            target_name = target_name.replace(".lora_B.weight", ".lora_B.default.weight")
            if target_name not in target:
                raise KeyError(
                    f"Adapter tensor has no model target: {source_name} -> {target_name}"
                )
            parameter = target[target_name]
            if tuple(parameter.shape) != tuple(value.shape):
                raise ValueError(
                    f"Shape mismatch for {target_name}: {parameter.shape} != {value.shape}"
                )
            parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
            loaded.add(target_name)
    expected = {name for name, _ in model.named_parameters() if "lora_" in name}
    if loaded != expected:
        missing = sorted(expected - loaded)
        extra = sorted(loaded - expected)
        raise RuntimeError(
            f"Incomplete initial adapter load: missing={missing[:5]}, extra={extra[:5]}"
        )
    return len(loaded)


def _base_module_from_lora_b(name: str) -> str:
    value = name
    for prefix in ("base_model.model.", "module.base_model.model."):
        if value.startswith(prefix):
            value = value[len(prefix) :]
    for suffix in (".lora_B.default.weight", ".lora_B.weight"):
        if value.endswith(suffix):
            return value[: -len(suffix)]
    raise ValueError(f"Not a LoRA-B parameter: {name}")
