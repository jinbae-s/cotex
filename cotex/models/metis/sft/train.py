# Modified for cotex: integrated sequential BA training with Metis.
# See LICENSE in the repository root for upstream terms.

"""Metis stage SFT with a fixed nested basis and frozen previous adapters."""

from contextlib import nullcontext
from pathlib import Path
import hashlib
import json
import os
import argparse
import time
from collections.abc import Mapping
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model
from .metis_processor import create_processor, MetisSFTDataset
from .dataset import seed_everything, single_item_collate, _base_module_from_lora_b
from .frozen_prefix import install_frozen_prefix
from .projection import NestedCallProjector
from safetensors.torch import load_file
from .storage import PROOF, ROOT, SPEC, allowed_basis


class BasisMapping(Mapping):
    """Load one module at a time so four node workers fit host memory."""

    def __init__(self, names):
        self.names = set(names)

    def __len__(self):
        return len(self.names)

    def __iter__(self):
        return iter(self.names)

    def __contains__(self, name):
        return name in self.names

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(name)
        return allowed_basis(name)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("ocr", "detection", "depth"), required=True)
    task = parser.parse_args().stage
    stage = SPEC["stages"][task]
    output = ROOT / task / "train"
    output.mkdir(parents=True, exist_ok=True)
    local = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    world = dist.get_world_size()
    assert world in (4, 8)
    seed_everything(23)
    processor = create_processor(SPEC["model"], SPEC["max_pixels"])
    processor.image_processor.size["shortest_edge"] = SPEC["min_pixels"]
    data = MetisSFTDataset(stage["dataset"], processor, 4096)
    assert len(data) == stage["rows"]
    # Training reads the prompt embedded in each trajectory, not the standalone file.
    expected = (Path(__file__).parents[1] / "prompts" / f"{task}.txt").read_text(encoding="utf-8")
    for index, messages in enumerate(data.frame["messages"]):
        if isinstance(messages, str):
            messages = json.loads(messages)
        if not len(messages) or messages[0]["role"] != "system" or messages[0]["content"] != expected:
            raise ValueError(f"{task} row {index} does not match the reference system prompt")
    base = Path(stage["dataset"]).parent
    mapping = base / "train_paths.json"
    paths = json.loads(mapping.read_text()) if mapping.is_file() else {}

    def resolve_input(value):
        if value in paths:
            return str(base / paths[value])
        if value.startswith("file://") or os.path.isabs(value):
            return value
        if len(value) < 256 and (base / value).is_file():
            return str(base / value)
        return value

    data.frame["images"] = data.frame["images"].map(lambda xs: [resolve_input(x) for x in xs])
    model = AutoModelForImageTextToText.from_pretrained(
        SPEC["model"],
        torch_dtype=torch.bfloat16,
        device_map={"": local},
        attn_implementation="sdpa",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False
    if stage["prefix"]:
        install_frozen_prefix(model, stage["prefix"])
    model = get_peft_model(
        model,
        LoraConfig(
            r=64,
            lora_alpha=128,
            lora_dropout=0,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    names = []
    for name, layer in model.named_modules():
        if hasattr(layer, "lora_B") and "default" in layer.lora_B:
            key = _base_module_from_lora_b(name + ".lora_B.default.weight")
            names.append(key)
    bases = BasisMapping(names)
    assert len(bases) == 252
    proof = json.loads(PROOF.read_text())
    assert proof["passed"] and set(proof["reports"]) == set(names)
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    assert len(parameters) == 504
    assert sum(".lora_A." in name for name, _ in parameters) == 252
    assert sum(".lora_B." in name for name, _ in parameters) == 252
    if task == "ocr":
        from .ocr_projection import NestedCallProjector as OCRProjector

        projector = OCRProjector(parameters, bases, local)
    else:
        projector = NestedCallProjector(
            parameters,
            bases,
            local,
            load_file(str(Path(stage["prefix"]) / "adapter_model.safetensors")),
        )
    projector.constrain_parameters_()
    del bases
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    assert model.training and model.is_gradient_checkpointing
    model.enable_input_require_grads()
    wrapped = DistributedDataParallel(
        model,
        device_ids=[local],
        find_unused_parameters=False,
        broadcast_buffers=False,
        gradient_as_bucket_view=(task == "depth"),
    )
    versions = {n: p._version for n, p in model.named_parameters() if not p.requires_grad}
    prefix_hash = {
        n: hashlib.sha256(b.cpu().contiguous().numpy().tobytes()).hexdigest()
        for n, b in model.named_buffers()
        if n.endswith(("prefix_A", "prefix_B"))
    }
    optimizer = torch.optim.AdamW([p for _, p in parameters], lr=SPEC["lr"], weight_decay=0)
    start = 0
    checkpoint = output / "resume.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert saved["task"] == task
        with torch.no_grad():
            for n, p in parameters:
                p.copy_(saved["parameters"][n].to(p.device))
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["step"]
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
    # Store full-vocabulary activations saved by the loss on host memory.
    # Backward receives the same values, on the original device and in the same dtype.
    vocab_size = model.config.text_config.vocab_size

    def pack_loss_tensor(tensor):
        if (
            tensor.is_cuda
            and tensor.ndim >= 2
            and tensor.shape[-1] == vocab_size
            and tensor.numel() * tensor.element_size() >= 64 * 1024**2
        ):
            return tensor.device, tensor.detach().cpu()
        return tensor.detach()

    def unpack_loss_tensor(saved_tensor):
        if isinstance(saved_tensor, tuple):
            device, tensor = saved_tensor
            return tensor.to(device)
        return saved_tensor

    for step in range(start, stage["steps"]):
        first = step * 8
        count = min(8, len(data) - first)
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, 8, world):
            slot = offset + rank
            active = slot < count
            batch = single_item_collate([data[first + slot if active else first]])
            batch.pop("row_index")
            batch = {
                k: v.to(local, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                for k, v in batch.items()
            }
            with wrapped.no_sync() if offset + world < 8 else nullcontext():
                with (
                    torch.autograd.graph.saved_tensors_hooks(pack_loss_tensor, unpack_loss_tensor)
                    if task == "depth"
                    else nullcontext()
                ):
                    loss = wrapped(**batch).loss
                assert torch.isfinite(loss)
                (loss * (world / count if active else 0)).backward()
        projector.project_()
        gradient = float(torch.nn.utils.clip_grad_norm_([p for _, p in parameters], 1.0))
        optimizer.step()
        projector.constrain_parameters_(optimizer)
        assert all(
            p._version == versions[n] for n, p in model.named_parameters() if not p.requires_grad
        )
        if step == start or (step + 1) % 25 == 0 or step + 1 == stage["steps"]:
            residual = projector.parameter_residual()
            assert residual < 5e-4, residual
            assert all(
                hashlib.sha256(b.cpu().contiguous().numpy().tobytes()).hexdigest() == prefix_hash[n]
                for n, b in model.named_buffers()
                if n in prefix_hash
            )
            if rank == 0:
                record = {
                    "task": task,
                    "step": step + 1,
                    "total_steps": stage["steps"],
                    "loss_rank0": float(loss.detach()),
                    "gradient_norm": gradient,
                    "outside_allowed_residual": residual,
                    "base_and_prefix_frozen": True,
                    "protected_rank": 64,
                    "new_task_rank": 64,
                    "time": time.time(),
                }
                save(output / "status.json", record)
                if step == start:
                    save(output / "initial_training_verified.json", record)
                import shutil

                estimated = sum(p.numel() * p.element_size() for _, p in parameters) * 3
                assert shutil.disk_usage(output).free > estimated + 20 * 1024**3
                torch.save(
                    {
                        "task": task,
                        "step": step + 1,
                        "parameters": {n: p.detach().cpu() for n, p in parameters},
                        "optimizer": optimizer.state_dict(),
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(),
                    },
                    output / "resume.pt.tmp",
                )
                (output / "resume.pt.tmp").replace(checkpoint)
            dist.barrier()
        del loss, batch
    if rank == 0:
        model.save_pretrained(
            output / "final", safe_serialization=True, save_embedding_layers=False
        )
        from .ba_protection import concatenate_export

        if stage["prefix"]:
            concatenate_export(output / "final", stage["prefix"], stage["rank"])
        processor.save_pretrained(output / "final")
        save(
            output / "completed.json",
            {
                "complete": True,
                "task": task,
                "steps": stage["steps"],
                "rows": len(data),
                "rank": stage["rank"],
                "protected_rank": 64,
            },
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
