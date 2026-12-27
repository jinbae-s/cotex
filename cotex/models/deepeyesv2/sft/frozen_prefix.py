"""Keep a previously learned LoRA delta fixed while training a fresh adapter."""

from pathlib import Path
import json
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file


class FrozenPrefixLinear(nn.Linear):
    def forward(self, x):
        result = F.linear(x, self.weight, self.bias)
        delta = (
            F.linear(F.linear(x.to(self.prefix_A.dtype), self.prefix_A), self.prefix_B)
            * self.prefix_scale
        )
        return (result + delta).to(result.dtype)


def install_frozen_prefix(model, adapter):
    config = json.loads((Path(adapter) / "adapter_config.json").read_text())
    assert (
        config["r"] in (64, 128)
        and config["lora_alpha"] == 2 * config["r"]
        and config["lora_dropout"] == 0
    )
    weights = load_file(str(Path(adapter) / "adapter_model.safetensors"))
    modules = dict(model.named_modules())
    installed = []
    for key, A in weights.items():
        if not key.endswith(".lora_A.weight"):
            continue
        name = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        old = modules[name]
        assert isinstance(old, nn.Linear)
        B = weights[key.replace(".lora_A.weight", ".lora_B.weight")]
        assert A.shape == (config["r"], old.in_features) and B.shape == (
            old.out_features,
            config["r"],
        )
        # Reuse the existing weight object without allocating or initializing a second weight.
        new = FrozenPrefixLinear.__new__(FrozenPrefixLinear)
        nn.Module.__init__(new)
        new.in_features = old.in_features
        new.out_features = old.out_features
        new.register_parameter("weight", old.weight)
        new.register_parameter("bias", old.bias)
        new.register_buffer("prefix_A", A.to(old.weight.device, dtype=torch.float32))
        new.register_buffer("prefix_B", B.to(old.weight.device, dtype=torch.float32))
        new.prefix_scale = float(config["lora_alpha"]) / config["r"]
        parent_name, leaf = name.rsplit(".", 1)
        setattr(modules[parent_name], leaf, new)
        installed.append(name)
    assert len(installed) == 196
    return installed
