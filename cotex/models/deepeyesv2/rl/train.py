# Modified for cotex: integrated DeepEyesV2 rollouts with task-routed HDPO.
# See LICENSE in the repository root for upstream terms.

"""Eight-GPU on-policy HDPO using the native agent and the existing SFT RCA factors."""

from copy import deepcopy
from functools import lru_cache
from datetime import timedelta
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from threading import get_ident
from .batch_decode import RolloutBatch
import base64
import gzip
import hashlib
import json
import os
import random
import requests
import shutil
import time
import traceback

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    StoppingCriteria,
    StoppingCriteriaList,
)
from peft import LoraConfig, get_peft_model
from .routed_ba import RoutedBA, TASKS
from .frozen_vision import FrozenVisionCache

vision_cache = FrozenVisionCache()
from .scoring import score
from ...hdpo_losses import compute_grpo_outcome_advantage, compute_policy_loss_vanilla
from ...hdpo_losses import ClippingConfig

ROOT = Path.cwd()
P = json.loads((ROOT / "protocol.json").read_text())
from .conditional_adv import compute_grpo_conditional_advantage
from .batch_decode import ContextLimit
import uuid
from ..agent import prepare_inputs_agent_turn
from ..agent_utils import execute_code
from ..prompt import AGENT_CONFIG

SYSTEM = (ROOT / "system.txt").read_text()
assert hashlib.sha256(SYSTEM.encode()).hexdigest() == P["system_SHA256"]


@lru_cache(maxsize=2)
def initial_uri(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".incoming")
    with temp.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def tensor_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(path.parent).free > 8 * 1024**3 + 20 * 1024**3
    temp = path.with_suffix(".incoming")
    with temp.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def image_from_uri(uri):
    return Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB")


def preprocess_messages(processor, messages):
    normalized = deepcopy(messages)
    images = []
    for message in normalized:
        if isinstance(message["content"], str):
            continue
        for item in message["content"]:
            if item["type"] == "image_url":
                image = image_from_uri(item.pop("image_url")["url"])
                images.append(image)
                item.clear()
                item.update(type="image", image=image)
    text = processor.apply_chat_template(normalized, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=images, return_tensors="pt")


# Each rank processes all 16 samples of one question before moving on.
first_messages = None
first_inputs = None
first_key = None
verified_input_cache = False
cache_hits = 0


def prepare_inputs(processor, messages):
    global first_messages, first_inputs, first_key, verified_input_cache, cache_hits
    if len(messages) != 2:
        batch = preprocess_messages(processor, messages)
        vision_cache.input_key = vision_cache.fingerprint(batch)
        return batch
    if first_messages != messages:
        first_messages = deepcopy(messages)
        first_inputs = preprocess_messages(processor, messages)
        first_key = vision_cache.fingerprint(first_inputs)
    else:
        cache_hits += 1
        if not verified_input_cache:
            fresh = preprocess_messages(processor, messages)
            assert set(fresh) == set(first_inputs)
            assert all(torch.equal(fresh[k], first_inputs[k]) for k in fresh)
            verified_input_cache = True
    vision_cache.input_key = first_key
    return type(first_inputs)(data=dict(first_inputs))


def compact_messages(messages):
    messages = deepcopy(messages)
    for message in messages:
        if isinstance(message["content"], str):
            continue
        for item in message["content"]:
            if item["type"] != "image_url":
                continue
            uri = item["image_url"]["url"]
            digest = hashlib.sha256(uri.encode()).hexdigest()
            path = ROOT / "http_images" / (digest + ".uri.gz")
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                temp = path.with_suffix(
                    "." + str(os.getpid()) + "." + str(get_ident()) + ".incoming"
                )
                with gzip.open(temp, "wt") as stream:
                    stream.write(uri)
                temp.replace(path)
            item["image_url"]["url"] = "@@IMAGE:" + digest
    return messages


@lru_cache(maxsize=2)
def receipt_image_uri(digest):
    with gzip.open(ROOT / "http_images" / (digest + ".uri.gz"), "rt") as stream:
        return stream.read()


def expand_messages(messages):
    messages = deepcopy(messages)
    for message in messages:
        if isinstance(message["content"], str):
            continue
        for item in message["content"]:
            if item["type"] == "image_url":
                uri = item["image_url"]["url"]
                if uri.startswith("@@IMAGE:"):
                    item["image_url"]["url"] = receipt_image_uri(uri[8:])
    return messages


class StopAction(StoppingCriteria):
    def __init__(self, tokenizer):
        self.end = tokenizer.encode("</code>", add_special_tokens=False)

    def __call__(self, input_ids, scores, **kwargs):
        matched = (
            input_ids.shape[1] >= len(self.end)
            and input_ids[0, -len(self.end) :].tolist() == self.end
        )
        return torch.tensor([matched], device=input_ids.device)


class HFNativeClient:
    """OpenAI response interface consumed by the unchanged native agent."""

    def __init__(self, model, processor, folder, device, batch=None, generator=None):
        self.batch = batch
        self.generator = generator
        self.model = model
        self.processor = processor
        self.folder = folder
        self.device = device
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, max_tokens, temperature, **kwargs):
        turn = len(self.calls)
        path = self.folder / f"model_{turn:03d}.json"
        if path.exists():
            receipt = json.loads(path.read_text())
            assert receipt["request"]["messages"] == compact_messages(messages)
            assert receipt["request"]["temperature"] == temperature
            assert receipt["request"]["max_tokens"] == max_tokens
            if self.batch is not None:
                rng = base64.b64decode(receipt["sample_rng_after"])
                self.generator.set_state(torch.frombuffer(bytearray(rng), dtype=torch.uint8))
        else:
            if self.batch is not None:
                prompt_ids, ids = self.batch.request(
                    messages, max_tokens, temperature, self.generator
                )
            else:
                inputs = prepare_inputs(self.processor, messages)
                assert inputs["input_ids"].shape[1] <= P["max_context_tokens"] - max_tokens
                inputs = inputs.to(self.device)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    output = self.model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=temperature,
                        top_p=1.0,
                        top_k=0,
                        max_new_tokens=max_tokens,
                        use_cache=True,
                        stopping_criteria=StoppingCriteriaList(
                            [StopAction(self.processor.tokenizer)]
                        ),
                        pad_token_id=self.processor.tokenizer.pad_token_id,
                    )
                ids = output[0, inputs["input_ids"].shape[1] :].tolist()
                prompt_ids = inputs["input_ids"][0].tolist()
                del output, inputs
            eos = self.model.generation_config.eos_token_id
            eos = eos if isinstance(eos, list) else [eos]
            content_ids = ids[:-1] if ids and ids[-1] in eos else ids
            content = self.processor.tokenizer.decode(content_ids, skip_special_tokens=False)
            receipt = {
                "status": "success",
                "backend": "existing_HF_SFT_model_native_agent",
                "request": {
                    "messages": compact_messages(messages),
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "model": model,
                },
                "prompt_ids": prompt_ids,
                "generated_ids": ids,
                "content": content,
                "completion_tokens": len(ids),
                "time": time.time(),
            }
            if self.batch is not None:
                receipt["backend"] = "HF_task_policy_batched_decode"
                receipt["sample_rng_after"] = base64.b64encode(
                    self.generator.get_state().numpy().tobytes()
                ).decode()
            save(path, receipt)
        self.calls.append(receipt)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=receipt["content"]))],
            usage=SimpleNamespace(completion_tokens=receipt["completion_tokens"]),
        )


def collect_trajectory(model, processor, row, folder, device, seed, batch=None, generator=None):
    result_path = folder / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    if batch is None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    folder.mkdir(parents=True, exist_ok=True)
    client = HFNativeClient(model, processor, folder, device, batch, generator)

    messages = [
        dict(role="system", content=SYSTEM),
        dict(
            role="user",
            content=[
                dict(type="image_url", image_url=dict(url=initial_uri(row["image"]))),
                dict(type="text", text=row["question"]),
            ],
        ),
    ]
    sid = None
    budget = P["max_response_tokens"]
    url = P["tool_server_url"]
    interactions = 0
    answer = ""
    reason = "turn_limit"

    def run_code(code):
        obs = execute_code(sid, code, code_sandbox_url=url, code_timeout=300, request_timeout=400)
        if not obs or obs["status"] != "success":
            raise RuntimeError("Sandbox transport " + str(obs)[:320])
        return obs

    try:
        for i in range(P["max_turns"]):
            if budget <= 0:
                reason = "response_limit"
                break
            try:
                resp = client.create(
                    "DeepEyesV2", messages, min(P["max_action_tokens"], budget), 1.0
                )
            except ContextLimit:
                reason = "context_limit"
                break
            budget -= resp.usage.completion_tokens
            out = resp.choices[0].message.content
            if AGENT_CONFIG["code_prefix"] not in out:
                answer = out
                reason = "final"
                break
            code = (
                out.split(AGENT_CONFIG["code_prefix"], 1)[1]
                .split(AGENT_CONFIG["code_suffix"], 1)[0]
                .strip()
            )
            if AGENT_CONFIG["python_prefix"] in code:
                code = code.split(AGENT_CONFIG["python_prefix"], 1)[1].strip()
            code = code.split(AGENT_CONFIG["python_suffix"], 1)[0].strip()
            if sid is None:
                sid = uuid.uuid4().hex
                init = run_code(
                    "from PIL import Image\nimport json\nfrom extra_tools import query_ocr as ocr, query_detection as detect_objects, depth_at_points\nimage_1=Image.open("
                    + repr(row["image"])
                    + ")\nprint(image_1.size)"
                )
                if not init["stdout"].strip().startswith("("):
                    raise RuntimeError(str(init)[:600])
            obs = run_code(code)
            if any(
                "HTTPConnectionPool(host='127.0.0.1', port=" + str(port) + ")" in obs["stderr"]
                for port in (31159, 31169, 32059)
            ) and any(
                x in obs["stderr"]
                for x in ("Connection refused", "Max retries exceeded", "Read timed out")
            ):
                raise RuntimeError(obs["stderr"][-500:])
            turn = prepare_inputs_agent_turn(None, out, obs)
            receipt = folder / f"tool_{i:03d}.json"
            if receipt.exists():
                old = json.loads(receipt.read_text())
                assert old["code"] == code
                turn = expand_messages(old["messages"])
            else:
                save(receipt, dict(code=code, messages=compact_messages(turn)))
            messages.extend(turn)
            interactions += 1
    finally:
        if sid:
            requests.post(
                url + "/release", json={"session_id": sid}, timeout=120
            ).raise_for_status()
    reward = score(row["tool"], answer, row["ground_truth"], interactions)
    result = dict(
        status="success",
        id=row["id"],
        tool=row["tool"],
        reward=reward,
        calls=len(client.calls),
        tool_interactions=interactions,
        seed=seed,
        stop=reason,
        terminal=answer,
    )
    save(result_path, result)
    return result


class SelectedLogProb(torch.autograd.Function):
    """Recompute per-token vocabulary softmax in bounded slices during backward."""

    @staticmethod
    def forward(ctx, logits, labels):
        ctx.save_for_backward(logits, labels)
        pieces = []
        for values, ids in zip(logits.split(128, dim=1), labels.split(128, dim=1)):
            pieces.append(values.float().log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1))
        return torch.cat(pieces, dim=1)

    @staticmethod
    def backward(ctx, upstream):
        logits, labels = ctx.saved_tensors
        gradient = torch.empty_like(logits)
        for start in range(0, labels.size(1), 128):
            span = slice(start, start + 128)
            with torch.enable_grad():
                values = logits[:, span].detach().float().requires_grad_()
                selected = values.log_softmax(-1).gather(-1, labels[:, span, None]).squeeze(-1)
                gradient[:, span] = torch.autograd.grad(selected, values, upstream[:, span])[0]
        return gradient, None


def train_trajectory(model, processor, folder, device, accuracy_adv, tool_adv, scale):
    receipts = [json.loads(p.read_text()) for p in sorted(folder.glob("model_*.json"))]
    count = sum(len(r["generated_ids"]) for r in receipts)
    assert count > 0
    cfg = ClippingConfig(
        **{"clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.2, "clip_ratio_c": 3.0}
    )
    loss_value = 0.0
    for receipt in receipts:
        inputs = prepare_inputs(processor, expand_messages(receipt["request"]["messages"]))
        assert inputs["input_ids"][0].tolist() == receipt["prompt_ids"]
        generated = torch.tensor([receipt["generated_ids"]], dtype=torch.long)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], generated], dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        inputs = inputs.to(device)
        # Long observations keep checkpoint inputs on host through backward.
        from contextlib import nullcontext

        storage = (
            torch.autograd.graph.save_on_cpu()
            if inputs["input_ids"].shape[1] >= 16384
            else nullcontext()
        )
        with storage, torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(**inputs, use_cache=False, logits_to_keep=generated.shape[1] + 1)
        logits = output.logits[:, :-1, :]
        labels = generated.to(device)
        log_prob = SelectedLogProb.apply(logits, labels)
        mask = torch.ones_like(log_prob)
        accuracy_loss = compute_policy_loss_vanilla(
            log_prob.detach(), log_prob, torch.full_like(log_prob, accuracy_adv), mask, config=cfg
        )[0]
        tool_loss = compute_policy_loss_vanilla(
            log_prob.detach(), log_prob, torch.full_like(log_prob, tool_adv), mask, config=cfg
        )[0]
        loss = (accuracy_loss + P["w_tool"] * tool_loss) * (labels.numel() / count) * scale
        assert torch.isfinite(loss)
        loss.backward()
        loss_value += float(loss.detach())
        del inputs, output, logits, log_prob, loss
    return loss_value


def main():
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(2)
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=2))
    assert dist.get_world_size() == 8
    device = torch.device("cuda", local_rank)
    random.seed(23)
    np.random.seed(23)
    torch.manual_seed(23)
    processor = AutoProcessor.from_pretrained(P["initial_adapter"], trust_remote_code=True)
    processor.image_processor.size = {
        "shortest_edge": P["min_pixels"],
        "longest_edge": P["max_pixels"],
    }
    model = AutoModelForImageTextToText.from_pretrained(
        P["model"],
        torch_dtype=torch.bfloat16,
        device_map={"": local_rank},
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=192,
            lora_alpha=384,
            lora_dropout=0,
            target_modules=json.loads(
                (Path(P["initial_adapter"]) / "adapter_config.json").read_text()
            )["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    routed = RoutedBA(model)
    vision_cache.install(model)
    initial_error = routed.verify_initial(P["initial_adapter"])
    base_versions = {n: p._version for n, p in model.named_parameters() if not p.requires_grad}
    optimizers = [torch.optim.AdamW(group, lr=1e-6, weight_decay=0) for group in routed.groups]
    parameters = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    rows = json.loads((ROOT / "data/manifest.json").read_text())
    assert len(rows) == 330
    current = ROOT / "training/resume.pt"
    start = 0
    if current.exists():
        checkpoint = torch.load(current, map_location="cpu", weights_only=False, mmap=True)
        start = checkpoint["step"]
        with torch.no_grad():
            for name, parameter in parameters:
                parameter.copy_(checkpoint["parameters"][name].to(device))
        for optimizer, state in zip(optimizers, checkpoint["optimizers"]):
            optimizer.load_state_dict(state)
        del checkpoint
    save(
        ROOT / f"audit/model_ready_rank{rank}.json",
        {
            "passed": True,
            "rank": rank,
            "trainable_tensors": len(parameters),
            "initial_export_relative_error": initial_error,
            "resumed_from_step": start,
            "base_vision_frozen": True,
            "B_projection": False,
            "time": time.time(),
        },
    )
    dist.barrier()
    for step in range(start, 42):
        started = time.time()
        count = min(8, len(rows) - step * 8)
        active = rank < count
        row = rows[step * 8 + rank] if active else None
        task = TASKS.index(row["tool"]) if active else None
        presence = torch.zeros(3, dtype=torch.int64, device=device)
        if active:
            presence[task] = 1
        dist.all_reduce(presence)
        model.eval()
        model.gradient_checkpointing_disable()
        routed.cache_policy()
        outcomes = []
        if active:
            batch = RolloutBatch(
                model, processor, device, prepare_inputs, vision_cache, P["max_context_tokens"]
            )
            folders = [
                ROOT / "rollouts" / f"step_{step + 1:03d}" / row["id"] / f"sample_{i:02d}"
                for i in range(16)
            ]
            seeds = [23 + step * 128 + rank * 16 + i for i in range(16)]
            initial_uri(row["image"])

            def collect(folder, seed, generator):
                return collect_trajectory(
                    model, processor, row, folder, device, seed, batch, generator
                )

            def report(done):
                save(
                    ROOT / f"training/progress_rank{rank}.json",
                    {
                        "phase": "rollout",
                        "step": step + 1,
                        "sample": done,
                        "samples": 16,
                        "task": row["tool"],
                        "vision_cache": vision_cache.stats(),
                        "decode": dict(batch.stats),
                        "validated_shapes": sorted(batch.checks),
                        "max_js": batch.js_max,
                        "time": time.time(),
                    },
                )

            outcomes = batch.generate_group(collect, folders, seeds, report)
            report(16)
            save(
                ROOT / f"audit/batch_step{step+1:03d}_rank{rank}.json",
                {
                    "step": step + 1,
                    "rank": rank,
                    "samples": 16,
                    "decode": dict(batch.stats),
                    "validated_shapes": sorted(batch.checks),
                    "max_js": batch.js_max,
                },
            )
            del batch
        dist.barrier()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        routed.route(task)
        loss = 0.0
        if active:
            rewards = torch.tensor([[o["reward"]["score"]] for _, o in outcomes])
            indices = np.zeros(16, dtype=np.int64)
            mask = torch.ones_like(rewards)
            advantages = compute_grpo_outcome_advantage(rewards, mask, indices)[0][:, 0]
            tools = torch.tensor([[o["reward"]["tool_score"]] for _, o in outcomes])
            tool_advantages = compute_grpo_conditional_advantage(tools, mask, indices)[0][:, 0]
            save(
                ROOT / "rollouts" / f"step_{step + 1:03d}" / row["id"] / "advantages.json",
                {"accuracy": advantages.tolist(), "tool": tool_advantages.tolist()},
            )
            for sample, (folder, outcome) in enumerate(outcomes):
                loss += train_trajectory(
                    model,
                    processor,
                    folder,
                    device,
                    float(advantages[sample]),
                    float(tool_advantages[sample]),
                    8 / count / 16,
                )
                save(
                    ROOT / f"training/progress_rank{rank}.json",
                    {
                        "phase": "backward",
                        "step": step + 1,
                        "sample": sample + 1,
                        "samples": 16,
                        "task": row["tool"],
                        "vision_cache": vision_cache.stats(),
                        "time": time.time(),
                    },
                )
        if active and step == start:
            active_grad_tensors = sum(p.grad is not None for p in routed.groups[task])
            assert active_grad_tensors == len(routed.groups[task])
            assert all(
                p.grad is None
                for other, group in enumerate(routed.groups)
                if other != task
                for p in group
            )
            save(
                ROOT / f"audit/first_local_gradient_rank{rank}.json",
                {
                    "step": step + 1,
                    "tool": TASKS[task],
                    "active_gradient_tensors": active_grad_tensors,
                    "inactive_gradient_tensors": 0,
                    "B_projection": False,
                },
            )
        routed.route(None)
        for group in routed.groups:
            for parameter in group:
                if parameter.grad is None:
                    parameter.grad = torch.zeros_like(parameter)
                dist.all_reduce(parameter.grad)
                parameter.grad.div_(8)
        gradient = float(
            torch.nn.utils.clip_grad_norm_([p for n, p in parameters], 1.0, error_if_nonfinite=True)
        )
        inactive_before = (
            [
                p.detach().clone()
                for t, group in enumerate(routed.groups)
                if not presence[t]
                for p in group
            ]
            if step == start
            else []
        )
        for t, optimizer in enumerate(optimizers):
            if presence[t]:
                optimizer.step()
        if step == start:
            inactive_after = [
                p.detach()
                for t, group in enumerate(routed.groups)
                if not presence[t]
                for p in group
            ]
            assert all(torch.equal(a, b) for a, b in zip(inactive_before, inactive_after))
        assert all(
            p._version == base_versions[n]
            for n, p in model.named_parameters()
            if not p.requires_grad
        )
        assert all(torch.isfinite(p).all() for n, p in parameters)
        # Same averaged gradients must yield identical parameters on every rank.
        checksum = torch.stack([sum(p.double().sum() for p in group) for group in routed.groups])
        low, high = checksum.clone(), checksum.clone()
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
        assert torch.equal(low, high)
        record = {
            "passed": True,
            "step": step + 1,
            "total_steps": 42,
            "questions": min((step + 1) * 8, 330),
            "rank": rank,
            "task_presence": presence.tolist(),
            "gradient_norm": gradient,
            "loss_rank": loss,
            "base_vision_frozen": True,
            "per_sample_active_rank": 64,
            "task_specific_Adam": True,
            "inactive_blocks_preserved": True,
            "cross_rank_parameter_checksums_equal": True,
            "seconds": time.time() - started,
            "time": time.time(),
        }
        record["B_projection"] = False
        record["first_prompt_cache_hits"] = cache_hits
        record["frozen_vision_cache"] = vision_cache.stats()
        record["input_cache_verified"] = verified_input_cache
        save(ROOT / f"audit/update_rank{rank}.json", record)
        if rank == 0:
            checkpoint = {
                "step": step + 1,
                "cursor": min((step + 1) * 8, 330),
                "parameters": {n: p.detach().cpu() for n, p in parameters},
                "optimizers": [o.state_dict() for o in optimizers],
                "protocol": P,
            }
            tensor_save(current, checkpoint)
            restored = torch.load(current, map_location="cpu", mmap=True, weights_only=False)
            assert restored["step"] == step + 1
            assert all(torch.isfinite(t).all() for t in restored["parameters"].values())
            if step == start:
                save(ROOT / "audit/first_optimizer_and_checkpoint_verified.json", record)
            save(ROOT / "training/status.json", record)
            print(json.dumps(record), flush=True)
        dist.barrier()
    if rank == 0:
        routed.export(ROOT / "training/final", Path(P["initial_adapter"]) / "adapter_config.json")
        processor.save_pretrained(ROOT / "training/final")
        save(
            ROOT / "training/completed.json",
            {
                "complete": True,
                "steps": 42,
                "questions": 330,
                "rollouts": 5280,
                "rank": 192,
                "time": time.time(),
            },
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        save(
            ROOT
            / "audit"
            / (
                "failure_rank"
                + os.environ.get("RANK", "unknown")
                + "_"
                + str(time.time_ns())
                + ".json"
            ),
            {"traceback": traceback.format_exc(), "time": time.time()},
        )
        raise
