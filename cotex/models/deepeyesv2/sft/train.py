# Modified for cotex: integrated sequential RCA training with DeepEyesV2.
# See LICENSE in the repository root for upstream terms.

"""DeepEyesV2 sequential RCA training with fixed allowed coordinates."""

import argparse, hashlib, json, os, time, math
from contextlib import nullcontext
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file

METHOD = "native_opener_and_python_or_toolname_gradient_hard_inside_call"
from .hard_inside_call_lora import HardInsideCall
from .dataset import seed_everything, ToolSFTDataset, single_item_collate, lora_named_parameters


ROOT = Path.cwd()
from .assistant_causal_loss import assistant_causal_loss
from .dataset import TARGET_MODULES

TARGET = TARGET_MODULES


def atomic_json(path, obj):
    t = path.with_suffix(path.suffix + ".tmp")
    t.write_text(json.dumps(obj, indent=2))
    t.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--lora-rank", type=int, choices=[64], required=True)
    p.add_argument("--stage", choices=("ocr", "detection", "depth"), required=True)
    p.add_argument("--assets", type=str, required=True)
    p.add_argument("--subspace-root")
    p.add_argument("--save-every", type=int, default=50)
    a = p.parse_args()
    spec = json.loads((Path(a.assets) / "run_spec.json").read_text())
    assert spec["task"] == a.stage
    if a.max_steps is None:
        a.max_steps = spec["total_steps"]
    if a.subspace_root is None:
        a.subspace_root = spec["subspace_root"]
    assert a.lr == spec["lr"] and 0 < a.max_steps <= spec["total_steps"]
    local = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    batch_per_task = 8
    microsteps = (batch_per_task + world - 1) // world
    assert a.max_steps <= math.ceil(spec["train_rows"] / batch_per_task)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl")
    os.chdir(ROOT)
    out = Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(23)
    strength = 1.0
    config = {
        **vars(a),
        "model": spec["model"],
        "init_adapter": None,
        "lora_rank": a.lora_rank,
        "lora_alpha": 2 * a.lora_rank,
        "target_modules": TARGET,
        "trainable": "A+C with B=R@C, fixed R",
        "seed": 23,
        "shuffle": False,
        "max_length": spec["max_length"],
        "batch_per_task": batch_per_task,
        "global_batch_size": 8,
        "world_size": world,
        "microbatches_per_task": microsteps,
        "epochs_per_task": 1,
        "projection_strength": strength,
        "projection_method": "hard_allowed_coordinates",
        "weight_decay": 0.0,
        "scheduler": "constant",
        "warmup": 0,
        "clip_grad_norm": 1.0,
        "sft_only": True,
        "loss_memory": "identical causal CE on supervised assistant positions selected before FP32 cast",
        "train_files": [spec["dataset"]],
        "subspace_root": str(Path(a.subspace_root).resolve()),
    }
    basis = Path(a.subspace_root)
    protection = json.loads((basis / "summary.json").read_text())
    assert (
        (basis / "completed.json").exists()
        and protection["sufficient"]
        and protection["method"] == METHOD
    )
    assert protection["protected_rank"] == 64
    assert len(protection["module_selection"]) == 196 and all(
        v["sufficient"] for v in protection["module_selection"]
    )
    config.update(
        protected_rank_per_module=64,
        protection_method=METHOD,
        candidate_rank_cap=None,
        calibration_sha256=protection["calibration_sha256"],
        subspace_sha256=protection["basis_sha256"],
    )
    if local == 0:
        # Hash the shared basis once per server.
        digest = hashlib.sha256()
        with (basis / "allowed.safetensors").open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        assert digest.hexdigest() == config["subspace_sha256"]
        del digest, chunk
    dist.barrier()
    config["hard_freeze_outside_call"] = True
    config["call_energy_target"] = None
    config["call_support_policy"] = "all_numerically_resolved_directions_no_energy_cutoff"
    assert (
        protection["call_energy_target"] is None
        and protection["call_support_policy"] == config["call_support_policy"]
    )
    config["allowed_rank_by_module"] = {
        v["module"]: v["allowed_rank"] for v in protection["module_selection"]
    }
    config["dataset_sha256"] = hashlib.sha256(
        Path(config["train_files"][0]).read_bytes()
    ).hexdigest()

    processor = AutoProcessor.from_pretrained(config["model"], trust_remote_code=True)
    processor.image_processor.max_pixels = 262144
    processor.image_processor.size["longest_edge"] = 262144
    datasets = [ToolSFTDataset(f, processor, spec["max_length"]) for f in config["train_files"]]
    assert all(len(d) == spec["train_rows"] for d in datasets)
    assert config["dataset_sha256"] == spec["dataset_sha256"]
    config.update(
        train_rows=spec["train_rows"],
        last_batch_size=spec["last_batch_size"],
        dataset_generation=spec["dataset_generation"],
        vision_and_projector_frozen=True,
    )
    root = Path(spec["image_root"])
    mapping = Path(spec["dataset"]).with_name("train_paths.json")
    paths = json.loads(mapping.read_text()) if mapping.is_file() else {}
    for data in datasets:
        data.frame["images"] = data.frame["images"].map(
            lambda xs: [str(root / paths.get(x, x)) for x in xs]
        )
    if rank == 0:
        atomic_json(out / "training_config.json", config)
    model = AutoModelForImageTextToText.from_pretrained(
        config["model"],
        torch_dtype=torch.bfloat16,
        device_map={"": local},
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    manifest = json.loads(
        (basis.parent / "full_delta/manifest.json").read_text()
    )
    checked = torch.zeros((), device=device, dtype=torch.int64)
    for n, m in model.named_modules():
        if n not in manifest:
            continue
        layer = int(n.split("layers.")[1].split(".")[0])
        if layer % world != rank:
            continue
        h = hashlib.sha256(
            m.weight.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        assert h == manifest[n]["loaded_bf16_target_sha256"], (
            "Calibration/training checkpoint mismatch",
            n,
        )
        checked += 1
    dist.all_reduce(checked)
    assert checked.item() == 196
    # Freeze the completed stages while fitting the new adapter.
    additional = spec["additional_protected_rank"]
    config.update(
        task=spec["task"],
        frozen_prefix_adapter=spec["frozen_prefix_adapter"],
        additional_protected_rank=additional,
        ocr_protection_root=spec["ocr_protection_root"],
        output_adapter_rank=spec["output_adapter_rank"],
        start_checkpoint=spec["frozen_prefix_adapter"] or "original_Deepeyesv2",
        prompt_version=spec["dataset_generation"],
        system_SHA256=spec["system_SHA256"],
    )
    if additional:
        qroot = Path(spec["ocr_protection_root"])
        qreceipt = json.loads((qroot / "completed.json").read_text())
        assert qreceipt["complete"] and qreceipt["modules"] == 196
        assert (
            qreceipt.get("additional_protected_rank", qreceipt.get("ocr_protected_rank"))
            == additional
        )
        assert (
            qreceipt.get("old_allowed_sha256", config["subspace_sha256"])
            == config["subspace_sha256"]
        )
        config["ocr_forbidden_sha256"] = qreceipt["basis_sha256"]
        if local == 0:
            digest = hashlib.sha256()
            with (qroot / "ocr_forbidden.safetensors").open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            assert digest.hexdigest() == config["ocr_forbidden_sha256"]
        dist.barrier()
    config["effective_protected_rank"] = 64 + additional
    reference = None
    reference_batch = None
    reference_position = None
    if rank == 0:
        reference_batch = single_item_collate([datasets[0][0]])
        reference_batch.pop("row_index")
        reference_batch.pop("labels")
        reference_batch = {
            k: v.to(device=device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
            for k, v in reference_batch.items()
        }
        reference_position = torch.tensor(
            [reference_batch["input_ids"].shape[1] - 2], device=device
        )
        if spec["frozen_prefix_adapter"]:
            from .dataset import load_initial_lora_weights

            ref = get_peft_model(
                model,
                LoraConfig(
                    r=spec["frozen_prefix_rank"],
                    lora_alpha=2 * spec["frozen_prefix_rank"],
                    target_modules=TARGET,
                    lora_dropout=0.0,
                    bias="none",
                    task_type="CAUSAL_LM",
                ),
            )
            load_initial_lora_weights(
                ref,
                spec["frozen_prefix_adapter"],
                spec["frozen_prefix_rank"],
                2 * spec["frozen_prefix_rank"],
            )
            ref.eval()
            with torch.no_grad():
                reference = (
                    ref(**reference_batch, logits_to_keep=reference_position)
                    .logits.detach()
                    .float()
                )
            model = ref.unload()
            del ref
        else:
            model.eval()
            with torch.no_grad():
                reference = (
                    model(**reference_batch, logits_to_keep=reference_position)
                    .logits.detach()
                    .float()
                )
    if spec["frozen_prefix_adapter"]:
        from .frozen_prefix import install_frozen_prefix

        assert len(install_frozen_prefix(model, spec["frozen_prefix_adapter"])) == 196
    seed_everything(23)
    model = get_peft_model(
        model,
        LoraConfig(
            r=a.lora_rank,
            lora_alpha=2 * a.lora_rank,
            target_modules=TARGET,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    projector = HardInsideCall(model, load_file(str(basis / "allowed.safetensors")), spec)
    if reference is not None:
        model.eval()
        with torch.no_grad():
            current = (
                model(**reference_batch, logits_to_keep=reference_position).logits.detach().float()
            )
        difference = float((current - reference).abs().max())
        assert difference == 0.0, ("New adapter changed initial model", difference)
        atomic_json(
            out / "initial_forward_preserved.json",
            {
                "max_logit_difference": difference,
                "reference": (
                    "previous stage adapter"
                    if spec["frozen_prefix_adapter"]
                    else "original Deepeyesv2"
                ),
                "initial_B_zero": True,
            },
        )
        del reference, current, reference_batch, reference_position
    prefix_fingerprints = {}
    for name, v in model.named_buffers():
        if name.endswith(("prefix_A", "prefix_B")):
            prefix_fingerprints[name] = hashlib.sha256(
                v.detach().cpu().numpy().tobytes()
            ).hexdigest()
    assert len(prefix_fingerprints) == (392 if spec["frozen_prefix_adapter"] else 0)
    named = lora_named_parameters(model)
    params = [v for _, v in named]
    assert len(named) == 392
    assert all("lora_" in n for n, v in model.named_parameters() if v.requires_grad)
    if rank == 0:
        digest = hashlib.sha256()
        for n, v in named:
            digest.update(n.encode())
            digest.update(v.detach().float().cpu().numpy().tobytes())
        atomic_json(
            out / "initialization.json",
            {
                "sha256": digest.hexdigest(),
                "trainable_parameters": sum(v.numel() for v in params),
                "protected_modules": 196,
                "protected_rank_total": 196 * (64 + spec["additional_protected_rank"]),
                "allowed_rank_total": projector.rank,
            },
        )
    if rank == 0:
        atomic_json(out / "training_config.json", config)
    wrapped = DDP(
        model,
        device_ids=[local],
        output_device=local,
        find_unused_parameters=False,
        broadcast_buffers=False,
    )
    optimizer = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    start = 0
    checkpoint = out / "resume.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        assert state["stage"] == a.stage and state["lr"] == a.lr
        previous_config = dict(state["config"])
        assert previous_config == config
        with torch.no_grad():
            for n, v in named:
                v.copy_(state["params"][n])
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
        resume_hash = hashlib.sha256()
        with checkpoint.open("rb") as resume_file:
            for resume_chunk in iter(lambda: resume_file.read(8 * 1024 * 1024), b""):
                resume_hash.update(resume_chunk)
        resume_info = {
            "rank": rank,
            "step": start,
            "checkpoint": str(checkpoint),
            "SHA256": resume_hash.hexdigest(),
        }
        gathered_resume = [None] * world
        dist.all_gather_object(gathered_resume, resume_info)
        assert (
            len({v["step"] for v in gathered_resume}) == 1
            and len({v["SHA256"] for v in gathered_resume}) == 1
        )
        if rank == 0:
            atomic_json(
                out / "resume_verified.json",
                {"all_ranks_same_step_and_SHA": True, "ranks": gathered_resume},
            )
            print("Verified committed resume", gathered_resume, flush=True)
    model.train()
    t0 = time.time()
    for step in range(start, a.max_steps):
        losses = []
        removed = []
        for data in datasets:
            actual_batch = min(batch_per_task, len(data) - step * batch_per_task)
            assert actual_batch > 0
            optimizer.zero_grad(set_to_none=True)
            local_loss = torch.zeros((), device=device)
            for micro in range(microsteps):
                slot = (rank - step) % world + micro * world
                active = slot < actual_batch
                idx = step * batch_per_task + slot if active else step * batch_per_task
                batch = single_item_collate([data[idx]])
                batch.pop("row_index")
                batch = {
                    k: v.to(
                        device=device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype
                    )
                    for k, v in batch.items()
                }
                # Accumulate ceil(global batch / world) microbatches; DDP averages across world;
                # world/batch_per_task gives the exact active-example mean.
                ctx = wrapped.no_sync() if micro + 1 < microsteps else nullcontext()
                with ctx:
                    labels = batch.pop("labels")
                    output = wrapped(**batch)
                    loss = assistant_causal_loss(output.logits, labels)
                    del output, labels
                    (loss * (world / actual_batch if active else 0.0)).backward()
                local_loss += loss.detach().float() * (1.0 if active else 0.0)
                del loss, batch
            dist.all_reduce(local_loss)
            losses.append(local_loss.item() / actual_batch)
            removed.append(projector.project_(strength))
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        optimizer.step()
        projector.constrain_parameters_(optimizer, strength)
        if step == start or (step + 1) % 5 == 0 or step + 1 == a.max_steps:
            ov = projector.parameter_residual()
            assert ov < 2e-5, ov
            if rank == 0:
                record = {
                    "step": step + 1,
                    "total_steps": a.max_steps,
                    "loss_" + a.stage: losses[0],
                    "gradient_norm": gn,
                    "B_outside_allowed_relative": ov,
                    "removed_gradient_norms": removed,
                    "elapsed_seconds": time.time() - t0,
                    "lr": a.lr,
                    "active_examples": actual_batch,
                }
                with (out / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(record) + "\n")
                atomic_json(out / "status.json", {"status": "training", **record})
                print(json.dumps(record), flush=True)
        if (step + 1) % a.save_every == 0 or step + 1 == a.max_steps:
            if rank == 0:
                payload = {
                    "params": {n: v.detach().cpu() for n, v in named},
                    "optimizer": optimizer.state_dict(),
                    "step": step + 1,
                    "stage": a.stage,
                    "lr": a.lr,
                    "config": config,
                }
                with (out / "resume.pt.tmp").open("wb") as checkpoint_file:
                    torch.save(payload, checkpoint_file)
                    checkpoint_file.flush()
                    os.fsync(checkpoint_file.fileno())
                (out / "resume.pt.tmp").replace(checkpoint)
                directory_fd = os.open(out, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
                del payload
            dist.barrier()
    for name, v in model.named_buffers():
        if name in prefix_fingerprints:
            assert (
                hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
                == prefix_fingerprints[name]
            ), ("Frozen OCR changed", name)
    if rank == 0:
        atomic_json(
            out / "frozen_prefix_verified.json",
            {"frozen_tensor_count": len(prefix_fingerprints), "unchanged": True},
        )
        projector.save_pretrained(out / "final")
        processor.save_pretrained(out / "final")
        atomic_json(
            out / "completed.json",
            {
                "status": "complete",
                "steps": a.max_steps,
                "stage": a.stage,
                "lr": a.lr,
                "config": config,
            },
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
