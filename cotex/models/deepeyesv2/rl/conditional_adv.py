# Copyright 2026 Accio Team, Alibaba Group
# Modified for cotex: adapted conditional GRPO from Metis for the DeepEyesV2 trainer.
# See LICENSE in the repository root for upstream terms.

import torch, numpy as np
from collections import defaultdict


def compute_grpo_conditional_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    config: object = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Conditional GRPO: computes advantage only among qualifying samples (score > 0)
    within each group. Qualifying = correct answer AND used tools (num_turns >= 1).

    Key behavior:
    - Groups with >=2 qualifying samples: standard within-group GRPO comparison.
    - Groups with 0 or 1 qualifying sample: advantage = 0 (no valid comparison).
      Unlike standard GRPO (which uses mean=0 for single samples), we cannot use
      mean=0 here because that would blindly reinforce any tool count. And cross-group
      baselines are not meaningful since different questions have different tool needs.
    - To improve data efficiency when qualifying samples are sparse, increase n
      (rollouts per prompt) rather than using a cross-group baseline.
    """
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]

        # Pass 1: Group only qualifying samples (score > 0 means correct AND used tools)
        for i in range(bsz):
            if scores[i] > 0.0:
                id2score[index[i]].append(scores[i])

        # Pass 2: Compute mean and std for each group
        for idx in id2score:
            if len(id2score[idx]) == 1:
                # Only 1 qualifying sample: no within-group comparison possible.
                # Set mean = score itself so advantage = 0.
                scores_tensor = torch.stack(id2score[idx])
                id2mean[idx] = scores_tensor[0]
                id2std[idx] = torch.tensor(1.0)
            else:  # len(id2score[idx]) >= 2
                # Multiple qualifying samples: standard GRPO comparison
                scores_tensor = torch.stack(id2score[idx])
                id2mean[idx] = torch.mean(scores_tensor)
                id2std[idx] = torch.std(scores_tensor)

        # Pass 3: Compute advantage
        advantages = torch.zeros_like(scores)
        for i in range(bsz):
            if scores[i] > 0.0:
                idx = index[i]
                adv_val = scores[i] - id2mean[idx]
                if norm_adv_by_std_in_grpo:
                    adv_val = adv_val / (id2std[idx] + epsilon)
                advantages[i] = adv_val

        advantages = advantages.unsqueeze(-1) * response_mask

    return advantages, advantages
