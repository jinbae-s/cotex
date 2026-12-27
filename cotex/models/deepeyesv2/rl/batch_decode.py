"""Batch independent rollout turns on the current HF policy. No weights or KV survive an optimizer step."""

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Queue, Empty
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from transformers import DynamicCache


class RolloutBatch:
    def __init__(self, policy, processor, device, prepare, vision, max_context):
        self.model = policy.get_base_model()
        self.processor = processor
        self.device = device
        self.prepare = prepare
        self.vision = vision
        self.max_context = max_context
        self.queue = Queue()
        self.stop_ids = processor.tokenizer.encode("</code>", add_special_tokens=False)
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.first = None
        self.stats = Counter()
        self.js_max = 0.0
        self.checks = set()
        cfg = self.model.config.text_config
        assert not getattr(cfg, "use_sliding_window", False)
        self.kv_per_token = (
            2
            * cfg.num_hidden_layers
            * cfg.num_key_value_heads
            * (getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
            * 2
        )
        self.closed = False

    def request(self, messages, limit, temperature, generator):
        if self.closed:
            raise RuntimeError("GPU rollout batch is closed")
        job = SimpleNamespace(
            messages=messages,
            limit=limit,
            temperature=temperature,
            generator=generator,
            future=Future(),
            tokens=[],
        )
        self.queue.put(job)
        return job.future.result()

    def prefill(self, job):
        inputs = job.inputs
        self.vision.input_key = job.image_key
        ids = inputs["input_ids"][0].tolist()
        job.prompt = ids
        job.length = len(ids)
        assert len(ids) + job.limit <= self.max_context and job.temperature == 1.0
        key = (ids, self.vision.input_key)
        if len(job.messages) == 2 and self.first is not None and self.first[0] == key:
            job.kv, job.delta, logits = self.first[1:]
            self.stats["shared_prefills"] += 1
        else:
            inputs = inputs.to(self.device)
            out = self.model(**inputs, use_cache=True, logits_to_keep=1, return_dict=True)
            job.kv = out.past_key_values.to_legacy_cache()
            job.delta = int(self.model.model.rope_deltas.item())
            logits = out.logits[0, -1].float()
            if len(job.messages) == 2:
                self.first = (key, job.kv, job.delta, logits)
        return logits

    def sample(self, jobs, logits):
        probs = logits.float().softmax(dim=-1)
        ids = torch.cat(
            [torch.multinomial(p, 1, generator=j.generator) for j, p in zip(jobs, probs)]
        ).tolist()
        for job, token in zip(jobs, ids):
            job.tokens.append(token)
            if (
                token in self.eos
                or job.tokens[-len(self.stop_ids) :] == self.stop_ids
                or len(job.tokens) >= job.limit
            ):
                job.future.set_result((job.prompt, job.tokens))
                self.stats["turns_completed"] += 1

    def pack(self, jobs):
        width = max(j.length for j in jobs)
        combined = []
        for layer in range(len(jobs[0].kv)):
            pair = []
            for axis in (0, 1):
                parts = [j.kv[layer][axis] for j in jobs]
                pair.append(
                    parts[0]
                    if len(jobs) == 1
                    else torch.cat(
                        [
                            F.pad(v, (0, 0, width - j.length, 0)) if j.length < width else v
                            for j, v in zip(jobs, parts)
                        ],
                        dim=0,
                    )
                )
            combined.append(tuple(pair))
        cache = DynamicCache.from_legacy_cache(tuple(combined))
        for j in jobs:
            j.kv = None
        return cache

    @staticmethod
    def unpack(cache, jobs):
        layers = cache.to_legacy_cache()
        for i, j in enumerate(jobs):
            if not j.future.done():
                j.kv = tuple(
                    (k[i : i + 1, :, -j.length :, :], v[i : i + 1, :, -j.length :, :])
                    for k, v in layers
                )

    def forward(self, jobs, cache):
        width = cache.get_seq_length()
        lens = torch.tensor([j.length for j in jobs], device=self.device)
        mask = torch.arange(width + 1, device=self.device)[None, :] >= (width - lens)[:, None]
        pos = (
            torch.tensor([j.length + j.delta for j in jobs], device=self.device)
            .view(1, -1, 1)
            .expand(3, -1, -1)
        )
        prev = torch.tensor([[j.tokens[-1]] for j in jobs], device=self.device)
        out = self.model(
            input_ids=prev,
            attention_mask=mask.long(),
            position_ids=pos,
            cache_position=torch.tensor([width], device=self.device),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        return out.logits[:, -1].float(), out.past_key_values

    def single(self, job, kv):
        self.model.model.rope_deltas = torch.tensor([[job.delta]], device=self.device)
        out = self.model(
            input_ids=torch.tensor([[job.tokens[-1]]], device=self.device),
            attention_mask=torch.ones((1, job.length + 1), dtype=torch.long, device=self.device),
            cache_position=torch.tensor([job.length], device=self.device),
            past_key_values=DynamicCache.from_legacy_cache(kv),
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        return out.logits[0, -1].float(), out.past_key_values.to_legacy_cache()

    def compare_group(self, jobs, refs, logits):
        native_logits, native_cache = [], []
        gaps = []
        for i, (j, kv) in enumerate(zip(jobs, refs)):
            one, future_kv = self.single(j, kv)
            native_logits.append(one)
            native_cache.append(future_kv)
            logp, logq = one.log_softmax(-1), logits[i].float().log_softmax(-1)
            logm = torch.logaddexp(logp, logq) - 0.6931471805599453
            gap = float(
                ((logp.exp() * (logp - logm)).sum() + (logq.exp() * (logq - logm)).sum()) / 2
            )
            if not (-1e-5 <= gap <= 0.7):
                raise RuntimeError(f"Invalid JS {gap}")
            gaps.append(gap)
        return max(gaps), torch.stack(native_logits), native_cache

    def generate_group(self, call, folders, seeds, progress):
        generators = [torch.Generator(device=self.device).manual_seed(seed) for seed in seeds]
        with ThreadPoolExecutor(max_workers=4) as cpu:
            futures = [
                cpu.submit(call, folder, seed, gen)
                for folder, seed, gen in zip(folders, seeds, generators)
            ]
            active = []
            cache = None
            deferred = None
            separate = False
            try:
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    while True:
                        if any(f.done() and f.exception() is not None for f in futures):
                            raise next(
                                f.exception()
                                for f in futures
                                if f.done() and f.exception() is not None
                            )
                        if not active and all(f.done() for f in futures):
                            break
                        if len(active) < 4 and (
                            deferred is not None or not self.queue.empty() or not active
                        ):
                            j = deferred
                            if j is None:
                                try:
                                    j = self.queue.get(timeout=0.025 if not active else 0)
                                except Empty:
                                    j = None
                            if j is not None:
                                deferred = j
                                if not hasattr(j, "inputs"):
                                    j.inputs = self.prepare(self.processor, j.messages)
                                    j.image_key = self.vision.input_key
                                n = j.inputs["input_ids"].shape[1]
                                j.limit = min(j.limit, self.max_context - n)
                                if j.limit <= 0:
                                    j.future.set_exception(ContextLimit())
                                    deferred = None
                                    continue
                                free = torch.cuda.mem_get_info(self.device)[0]
                                worst = max([n] + [a.length for a in active])
                                # Reserve space for prefill and for repacking the existing KV tensors.
                                need = (len(active) + 1) * worst * self.kv_per_token * 3 + n * 65536
                                if not active or (
                                    free > need + 4 * 1024**3 and worst * (len(active) + 1) <= 49152
                                ):
                                    if cache is not None:
                                        self.unpack(cache, active)
                                        cache = None
                                    scores = self.prefill(j)
                                    del j.inputs
                                    self.sample([j], scores[None])
                                    deferred = None
                                    separate = False
                                    if not j.future.done():
                                        active.append(j)
                                    continue
                        if not active:
                            continue
                        shape_kind = "ragged" if len({a.length for a in active}) > 1 else "equal"
                        width_used = len(active)
                        if separate or len(active) == 1:
                            scores = []
                            for j in active:
                                out, j.kv = self.single(j, j.kv)
                                scores.append(out)
                            logits = torch.stack(scores)
                            width_used = 1
                        else:
                            check = cache is None
                            refs = [j.kv for j in active] if check else None
                            if check:
                                cache = self.pack(active)
                            logits, cache = self.forward(active, cache)
                            if check:
                                gap, native_logits, native_kvs = self.compare_group(
                                    active, refs, logits
                                )
                                if gap >= 0.005:
                                    self.stats["fallback_groups"] += 1
                                    separate = True
                                    cache = None
                                    logits = native_logits
                                    width_used = 1
                                    for j, kv in zip(active, native_kvs):
                                        j.kv = kv
                                else:
                                    self.js_max = max(self.js_max, gap)
                                    self.stats["verified_groups"] += 1
                                    self.checks.add(shape_kind)
                                del refs, native_kvs, native_logits
                        for a in active:
                            a.length += 1
                        self.stats[f"decode_batch_{width_used}"] += (
                            len(active) if width_used == 1 else 1
                        )
                        self.sample(active, logits)
                        if any(j.future.done() for j in active):
                            if cache is not None:
                                self.unpack(cache, active)
                            cache = None
                            separate = False
                            active = [j for j in active if not j.future.done()]
                        done = sum(f.done() for f in futures)
                        if done != self.stats.get("trajectories", 0):
                            self.stats["trajectories"] = done
                            progress(done)
            finally:
                self.closed = True
                # Wake agent threads, including requests racing with an error in the GPU loop.
                while not all(f.done() for f in futures):
                    for j in [*active, deferred]:
                        if j is not None and not j.future.done():
                            j.future.set_exception(RuntimeError("Decoder closed"))
                    try:
                        j = self.queue.get(timeout=0.02)
                    except Empty:
                        continue
                    if not j.future.done():
                        j.future.set_exception(RuntimeError("Decoder closed"))
            return [(folder, f.result()) for folder, f in zip(folders, futures)]


class ContextLimit(Exception):
    pass
