import json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file


def protected_columns(r, previous):
    if previous is None:
        return r.new_empty(r.shape[0], 0)
    coord = r.T @ previous.to(device=r.device, dtype=r.dtype)
    q, _ = torch.linalg.qr(coord, mode="reduced")
    return r @ q


def project(r, u, value):
    x = value.float()
    projected = r @ (r.T @ x)
    return projected - u @ (u.T @ x)


def concatenate_export(final, prefix, expected):
    cfg = json.loads((final / "adapter_config.json").read_text())
    p = load_file(str(Path(prefix) / "adapter_model.safetensors"))
    a = load_file(str(final / "adapter_model.safetensors"))
    assert set(a) == set(p) and len(a) == 504 and cfg["r"] == 64
    weights = {}
    for key, x in a.items():
        axis = 0 if ".lora_A." in key else 1
        assert x.shape[axis] == 64 and p[key].shape[axis] == expected - 64
        weights[key] = torch.cat((p[key], x.float()), dim=axis).contiguous()
    dest = final / "adapter_model.safetensors"
    temp = dest.with_suffix(".incoming")
    save_file(weights, str(temp))
    check = load_file(str(temp))
    for key, x in p.items():
        axis = 0 if ".lora_A." in key else 1
        assert torch.equal(check[key].narrow(axis, 0, expected - 64), x)
    temp.replace(dest)
    cfg.update(r=expected, lora_alpha=2 * expected)
    (final / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
