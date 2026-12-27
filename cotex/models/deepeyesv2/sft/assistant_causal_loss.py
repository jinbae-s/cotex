import torch.nn.functional as F


def assistant_causal_loss(logits, labels):
    # The causal CE ignores all system/user/image/assistant-header positions.
    # Select the same supervised positions before the FP32 softmax allocation.
    targets = labels[..., 1:].contiguous().reshape(-1)
    source = logits[..., :-1, :].reshape(-1, logits.size(-1))
    selected = targets.ne(-100)
    assert selected.any(), "No assistant tokens"
    return F.cross_entropy(source[selected].float(), targets[selected], reduction="mean")
