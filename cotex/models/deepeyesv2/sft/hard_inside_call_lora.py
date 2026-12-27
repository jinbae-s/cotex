"""Effective delta W = R C A, with frozen R and frozen original base weights."""

from pathlib import Path
import torch
import json
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file


class RestrictedB(nn.Module):
    def __init__(self, old, basis, forbidden):
        super().__init__()
        q = basis.to(device=old.weight.device, dtype=old.weight.dtype)
        assert q.shape[0] == old.weight.shape[0]
        self.register_buffer("allowed_basis", q, persistent=False)
        z = forbidden.to(device=q.device, dtype=q.dtype)
        assert z.shape[0] == q.shape[1]
        if z.shape[1]:
            assert (
                z.T @ z - torch.eye(z.shape[1], device=z.device, dtype=z.dtype)
            ).abs().max() < 2e-5
        self.register_buffer("additional_forbidden", z, persistent=False)
        self.coefficient = nn.Parameter((q.T @ old.weight.detach()).contiguous())
        self.in_features = old.in_features
        self.out_features = old.out_features
        self.bias = None

    @property
    def weight(self):
        q = self.additional_forbidden
        c = self.coefficient - q @ (q.T @ self.coefficient)
        return self.allowed_basis @ c

    def forward(self, x):
        return F.linear(x, self.weight)


class HardInsideCall:
    def __init__(self, model, bases, spec):
        from .dataset import _base_module_from_lora_b

        self.model = model
        self.items = []
        self.spec = spec
        additional = self.spec["additional_protected_rank"]
        if additional:
            qr = Path(self.spec["ocr_protection_root"])
            receipt = json.loads((qr / "completed.json").read_text())
            assert (
                receipt["complete"]
                and receipt.get("additional_protected_rank", receipt.get("ocr_protected_rank"))
                == additional
            )
            forbidden = load_file(str(qr / "ocr_forbidden.safetensors"))
        else:
            forbidden = {k: torch.empty(v.shape[1], 0, dtype=v.dtype) for k, v in bases.items()}
        for name, layer in list(model.named_modules()):
            if not hasattr(layer, "lora_B") or "default" not in layer.lora_B:
                continue
            key = _base_module_from_lora_b(name + ".lora_B.default.weight")
            if key not in bases:
                hits = [k for k in bases if k.endswith(key) or key.endswith(k)]
                assert len(hits) == 1, (name, hits)
                key = hits[0]
            replacement = RestrictedB(layer.lora_B["default"], bases[key], forbidden[key])
            layer.lora_B["default"] = replacement
            self.items.append((name, layer, replacement))
        assert len(self.items) == len(bases) == 196
        self.rank = sum(v.allowed_basis.shape[1] for _, _, v in self.items)
        assert all(
            "lora_A" in n or "lora_B.default.coefficient" in n
            for n, p in model.named_parameters()
            if p.requires_grad
        )

    def project_(self, strength=1.0):
        assert strength == 1.0
        return 0.0

    def constrain_parameters_(self, optimizer=None, strength=1.0):
        assert strength == 1.0

    @torch.no_grad()
    def parameter_residual(self):
        num = den = None
        for _, _, b in self.items:
            w = b.weight.float()
            q = b.allowed_basis.float()
            a = (w - q @ (q.T @ w)).square().sum()
            d = w.square().sum()
            num = a if num is None else num + a
            den = d if den is None else den + d
        old = (num / den.clamp_min(1e-30)).sqrt().item()
        extra = 0.0
        for _, _, b in self.items:
            z = b.additional_forbidden
            c = b.coefficient - z @ (z.T @ b.coefficient)
            extra = max(extra, float((z.T @ c).norm() / c.norm().clamp_min(1e-30)))
        return max(old, extra)

    @torch.no_grad()
    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        weights = {}
        for name, layer, b in self.items:
            weights[name + ".lora_A.weight"] = (
                layer.lora_A["default"].weight.detach().float().cpu().contiguous()
            )
            weights[name + ".lora_B.weight"] = b.weight.detach().float().cpu().contiguous()
        assert len(weights) == 392
        self.model.peft_config["default"].save_pretrained(path)
        if self.spec["frozen_prefix_adapter"]:
            prefix = load_file(
                str(Path(self.spec["frozen_prefix_adapter"]) / "adapter_model.safetensors")
            )
            assert set(prefix) == set(weights)
            weights = {
                k: torch.cat([prefix[k].float(), v], dim=0 if ".lora_A." in k else 1).contiguous()
                for k, v in weights.items()
            }
            cfg = json.loads((path / "adapter_config.json").read_text())
            cfg.update(
                r=self.spec["output_adapter_rank"], lora_alpha=2 * self.spec["output_adapter_rank"]
            )
            (path / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        save_file(weights, str(path / "adapter_model.safetensors"))
