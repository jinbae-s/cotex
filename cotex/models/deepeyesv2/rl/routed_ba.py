from pathlib import Path
import json, torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

TASKS = ("ocr", "detection", "depth")


class RoutedLinear(nn.Module):
    def __init__(self, base, aa, bb):
        super().__init__()
        device = base.weight.device
        self.base_layer = base
        self.A = nn.ParameterList(
            [nn.Parameter(a.to(device, dtype=torch.float32).clone()) for a in aa.split(64, dim=0)]
        )
        self.B = nn.ParameterList(
            [nn.Parameter(b.to(device, dtype=torch.float32).clone()) for b in bb.split(64, dim=1)]
        )
        self.active = None

    @torch.no_grad()
    def cache_policy(self):
        self.cached_A = torch.cat(list(self.A), dim=0)
        self.cached_B = torch.cat(list(self.B), dim=1)

    def forward(self, x):
        baseline = self.base_layer(x)
        with torch.autocast("cuda", enabled=False):
            x = x.float()
            t = self.active
            if t is None:
                delta = F.linear(F.linear(x, self.cached_A), self.cached_B)
            else:
                delta = F.linear(F.linear(x, self.cached_A), self.cached_B) + F.linear(
                    F.linear(x, self.A[t]), self.B[t]
                )
        return (baseline.float() + 2.0 * delta).to(baseline.dtype)


class RoutedBA:
    def __init__(self, model):
        root = Path.cwd()
        spec = json.loads((root / "protocol.json").read_text())
        tensors = load_file(str(Path(spec["initial_adapter"]) / "adapter_model.safetensors"))
        self.items = []
        for name, layer in list(model.named_modules()):
            if not hasattr(layer, "lora_B") or "default" not in layer.lora_B:
                continue
            m = RoutedLinear(
                layer.base_layer, tensors[name + ".lora_A.weight"], tensors[name + ".lora_B.weight"]
            )
            parent, child = name.rsplit(".", 1)
            model.get_submodule(parent)._modules[child] = m
            self.items.append((name, m))
        assert len(self.items) == 196
        self.groups = [[p for _, m in self.items for p in (m.A[t], m.B[t])] for t in range(3)]
        assert {id(p) for p in model.parameters() if p.requires_grad} == {
            id(p) for g in self.groups for p in g
        }

    @torch.no_grad()
    def route(self, task):
        for _, m in self.items:
            if m.active == task:
                continue
            if m.active is not None:
                t = m.active
                m.cached_A[t * 64 : (t + 1) * 64].copy_(m.A[t])
            if task is not None:
                m.cached_A[task * 64 : (task + 1) * 64].zero_()
            m.active = task

    @torch.no_grad()
    def cache_policy(self):
        self.route(None)
        for _, m in self.items:
            m.cache_policy()

    @torch.no_grad()
    def verify_initial(self, checkpoint):
        ref = load_file(str(Path(checkpoint) / "adapter_model.safetensors"))
        for name, m in self.items:
            assert torch.equal(torch.cat(list(m.A), dim=0).cpu(), ref[name + ".lora_A.weight"])
            assert torch.equal(torch.cat(list(m.B), dim=1).cpu(), ref[name + ".lora_B.weight"])
        return 0.0

    @torch.no_grad()
    def export(self, path, config):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for name, m in self.items:
            tensors[name + ".lora_A.weight"] = torch.cat(list(m.A), dim=0).cpu().contiguous()
            tensors[name + ".lora_B.weight"] = torch.cat(list(m.B), dim=1).cpu().contiguous()
        save_file(tensors, str(path / "adapter_model.safetensors"))
        (path / "adapter_config.json").write_bytes(Path(config).read_bytes())
