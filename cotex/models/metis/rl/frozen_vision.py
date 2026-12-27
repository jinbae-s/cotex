from collections import OrderedDict
import hashlib
import torch


class FrozenVisionCache:
    """One process-local, bounded CPU cache for frozen Qwen3-VL image outputs."""

    def __init__(self, budget=1024**3):
        self.entries = OrderedDict()
        self.budget = budget
        self.bytes = 0
        self.input_key = None
        self.verified = set()
        self.hits = {False: 0, True: 0}
        self.misses = {False: 0, True: 0}

    @staticmethod
    def fingerprint(inputs):
        digest = hashlib.sha256()
        for name in ("pixel_values", "image_grid_thw"):
            t = inputs[name]
            assert t.device.type == "cpu" and not t.requires_grad
            digest.update(str((name, t.dtype, tuple(t.shape))).encode())
            digest.update(memoryview(t.detach().contiguous().view(torch.uint8).numpy()).cast("B"))
        return digest.digest()

    def install(self, model):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

        targets = [m for m in model.modules() if isinstance(m, Qwen3VLModel)]
        assert len(targets) == 1
        core = targets[0]
        assert not any(p.requires_grad for p in core.visual.parameters())
        assert all(getattr(m, "attention_dropout", 0) == 0 for m in core.visual.modules())
        assert all(
            m.p == 0
            for m in core.visual.modules()
            if isinstance(m, torch.nn.modules.dropout._DropoutNd)
        )
        original = core.get_image_features

        def features(pixel_values, image_grid_thw=None):
            mode = core.visual.training
            if self.input_key is None or pixel_values.requires_grad or image_grid_thw is None:
                return original(pixel_values, image_grid_thw)
            key = (
                self.input_key,
                mode,
                torch.is_grad_enabled(),
                torch.is_inference_mode_enabled(),
                pixel_values.dtype,
                torch.is_autocast_enabled(),
                torch.get_autocast_gpu_dtype(),
            )
            entry = self.entries.get(key)
            if entry is not None:
                cached, size = entry
                values = tuple(t.to(pixel_values.device) for t in cached[0]), [
                    t.to(pixel_values.device) for t in cached[1]
                ]
                if key[1:] not in self.verified:
                    fresh = original(pixel_values, image_grid_thw)
                    assert len(values[0]) == len(fresh[0]) and len(values[1]) == len(fresh[1])
                    assert all(
                        not t.requires_grad and a.dtype == t.dtype and torch.equal(a, t)
                        for a, t in zip([*values[0], *values[1]], [*fresh[0], *fresh[1]])
                    )
                    self.verified.add(key[1:])
                self.entries.move_to_end(key)
                self.hits[mode] += 1
                return values
            result = original(pixel_values, image_grid_thw)
            self.misses[mode] += 1
            tensors = [*result[0], *result[1]]
            size = sum(t.numel() * t.element_size() for t in tensors)
            if any(t.requires_grad for t in tensors) or size > self.budget:
                return result
            while self.bytes + size > self.budget:
                _, (_, old_size) = self.entries.popitem(last=False)
                self.bytes -= old_size
            stored = tuple(t.detach().cpu() for t in result[0]), [
                t.detach().cpu() for t in result[1]
            ]
            self.entries[key] = stored, size
            self.bytes += size
            return result

        core.get_image_features = features

    def stats(self):
        return dict(
            rollout_hits=self.hits[False],
            backward_hits=self.hits[True],
            rollout_misses=self.misses[False],
            backward_misses=self.misses[True],
            equality_verified_modes=sorted({x[0] for x in self.verified}),
            resident_cpu_bytes=self.bytes,
        )
