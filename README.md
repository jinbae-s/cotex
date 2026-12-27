# COTEX

Train Metis or DeepEyesV2 on OCR, detection and depth tasks with sequential SFT and HDPO.

## Environment

Use Linux, Python 3.12 and NVIDIA GPUs. The reference setup uses PyTorch 2.8 with CUDA 12.8. Run from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,tools]'
export MODEL=metis  # or deepeyesv2
```

Weights, calibration artifacts and prepared data are required separately. This release uses Metis BA and DeepEyesV2 RCA with no in-context images in SFT or HDPO.

```text
assets/<model>/
  model/          # Hugging Face weights, tokenizer and processor
  calibration/    # Model-specific basis and protection files
  sft/            # {ocr,detection,depth}/train.parquet
  rl/             # manifest.json and images/
assets/tools/     # SVTRv2/, ocr-best.pth, grounding-dino-base/, upstream_v1/, depth_weights/
```

- Metis requires `calibration/basis/` and `calibration/analysis_verified.json`. The original `archive/basis/` and `audit/analysis_verified.json` layout also works under `calibration/`.
- DeepEyesV2 requires the original Parquet files matching the [reference hashes](cotex/models/deepeyesv2/sft/profile.json), plus `basis/`, `full_delta/manifest.json`, `detection/protection/` and `depth/protection/` under `calibration/`. Each protection directory needs `completed.json` and `ocr_forbidden.safetensors` from the corresponding previous adapter.
- Each SFT row contains `messages` with the stage system prompt and `images`. To relocate images, put a `train_paths.json` mapping original paths to local paths next to each Parquet file.
- The RL manifest is a JSON array in training order, with 166 OCR, 87 detection and 77 depth rows. Each row needs `id`, `tool`, `question`, `ground_truth` and an `image` path relative to `rl/images/`.

## Training

### 1. Supervised fine-tuning

```bash
cotex sft --model "$MODEL" --stage all --gpus 8
```

This trains OCR → Detection → Depth in order. Use `--gpus 4` for four GPUs. Each stage writes its adapter to `runs/<model>/sft/<stage>/train/final/`.

### 2. Reinforcement learning

Run each service in a separate terminal with the same virtual environment and `MODEL`. The gateway executes generated Python, so use an isolated environment without credentials.

```bash
CUDA_VISIBLE_DEVICES=5 cotex tools --model "$MODEL" --service ocr
CUDA_VISIBLE_DEVICES=6 cotex tools --model "$MODEL" --service detection
CUDA_VISIBLE_DEVICES=7 cotex tools --model "$MODEL" --service depth
cotex tools --model "$MODEL" --service gateway
```

Start HDPO on eight GPUs once the services are ready. It loads the Depth adapter and writes the trained policy to `runs/<model>/rl/training/final/`.

```bash
cotex rl --model "$MODEL"
```

| Training code | SFT | HDPO |
| --- | --- | --- |
| Metis | [train.py](cotex/models/metis/sft/train.py) | [train.py](cotex/models/metis/rl/train.py) |
| DeepEyesV2 | [train.py](cotex/models/deepeyesv2/sft/train.py) | [train.py](cotex/models/deepeyesv2/rl/train.py) |

## Citation

If you use cotex in your research, please cite [our paper](https://arxiv.org/abs/2611.23810).

```bibtex
@misc{seo2026cotex,
      title={Continual Tool-Space Extension Learning for Multimodal Agents},
      author={Jinbae Seo and Jungin Park and Hyunsung Jang and Namkoo Ha and Jiyoung Lee and Kwanghoon Sohn},
      year={2026},
      eprint={2611.23810},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2611.23810},
}
```

## Acknowledgement

Our implementation builds on [DeepEyesV2](https://github.com/Visual-Agent/DeepEyesV2) and [Metis](https://github.com/Accio-Lab/Metis). We use [Transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft) for adapter training. Our RL and tool execution code draws on [verl](https://github.com/verl-project/verl), [verl-tool](https://github.com/TIGER-AI-Lab/verl-tool) and [TRL](https://github.com/huggingface/trl).

We use [SVTRv2 from OpenOCR](https://github.com/Topdu/OpenOCR) for text recognition, [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) for object detection and [Depth Anything](https://github.com/LiheYoung/Depth-Anything) for relative depth estimation. We thank the authors and maintainers for sharing their work.

## License

The [Apache 2.0 license](LICENSE) covers the adapted [DeepEyesV2](https://github.com/Visual-Agent/DeepEyesV2) and [Metis](https://github.com/Accio-Lab/Metis) components, including the upstream RL utilities. Original cotex contributions have no separate license grant.

- Metis — Copyright 2026 Accio Team, Alibaba Group
- RL utilities — Copyright 2024 Bytedance Ltd. and/or its affiliates. Copyright 2022 The HuggingFace Team. All rights reserved.
