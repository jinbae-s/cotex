import torch
from .ba_protection import protected_columns, project


class NestedCallProjector:
    """B <- R R^T B, where col(R) is inside call space and excludes selection.
    Project gradients AND parameters/first moments because Adam's diagonal
    preconditioner does not commute with an arbitrary dense projector.
    """

    def __init__(self, named, bases, device, prefix):
        from .dataset import _base_module_from_lora_b

        self.items = []
        for n, p in named:
            if ".lora_B" not in n:
                continue
            module = _base_module_from_lora_b(n)
            if module not in bases:
                matches = [k for k in bases if k.endswith(module) or module.endswith(k)]
                assert len(matches) == 1, (n, matches)
                module = matches[0]
            r = bases[module].to(device=device, dtype=torch.float32)
            assert r.shape[0] == p.shape[0] and r.shape[1] > 0
            u = protected_columns(r, prefix["base_model.model." + module + ".lora_B.weight"])
            self.items.append((n, p, r, u))
        assert len(self.items) == len(bases) == 252
        self.rank = sum(r.shape[1] for _, _, r, u in self.items)

    @torch.no_grad()
    def project_(self, strength=1.0):
        assert strength == 1.0
        removed = torch.zeros((), device=self.items[0][1].device)
        for _, p, r, u in self.items:
            if p.grad is None:
                continue
            g = p.grad.float()
            v = project(r, u, g)
            removed += (g - v).square().sum()
            p.grad.copy_(v.to(p.grad.dtype))
        return removed.sqrt().item()

    @torch.no_grad()
    def constrain_parameters_(self, optimizer=None, strength=1.0):
        assert strength == 1.0
        for _, p, r, u in self.items:
            p.copy_((project(r, u, p)).to(p.dtype))
            if optimizer is not None:
                momentum = optimizer.state.get(p, {}).get("exp_avg")
                if momentum is not None:
                    momentum.copy_((project(r, u, momentum)).to(momentum.dtype))

    @torch.no_grad()
    def parameter_residual(self):
        num = torch.zeros((), device=self.items[0][1].device)
        den = num.clone()
        for _, p, r, u in self.items:
            v = p.float()
            num += (v - project(r, u, v)).square().sum()
            den += v.square().sum()
        return (num / den.clamp_min(1e-30)).sqrt().item()
