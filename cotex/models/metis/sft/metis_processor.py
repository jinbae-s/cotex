"""Preserve system visual examples when rendering the existing trajectories."""

from transformers import AutoProcessor
from .dataset import ToolSFTDataset


def create_processor(model_path, pixels):
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    processor.image_processor.size = {"shortest_edge": 4096, "longest_edge": pixels}
    original = "{%- if 'text' in content %}"
    replacement = (
        "{%- if content.type == 'image' or 'image' in content or 'image_url' in content %}"
        "{{- '<|vision_start|><|image_pad|><|vision_end|>' }}"
        "{%- elif 'text' in content %}"
    )
    assert processor.chat_template.count(original) == 2
    processor.chat_template = processor.chat_template.replace(original, replacement)
    return processor


class MetisSFTDataset(ToolSFTDataset):
    def __getitem__(self, index):
        batch = super().__getitem__(index)
        image_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        image_tokens = batch["input_ids"] == image_id
        expected = (
            int(batch["image_grid_thw"].prod(-1).sum())
            // self.processor.image_processor.merge_size**2
        )
        assert int(image_tokens.sum()) == expected, (index, int(image_tokens.sum()), expected)
        assert (batch["labels"][image_tokens] == -100).all(), index
        return batch
