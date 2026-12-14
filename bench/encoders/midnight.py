"""kaiko-ai Midnight-12k (ViT-g/14, DINOv2-based, MIT), loaded with transformers AutoModel.

Follows the model card (https://huggingface.co/kaiko-ai/midnight):
* input 224x224, normalised with mean = std = (0.5, 0.5, 0.5) (NOT ImageNet stats);
* tile embedding = concat(CLS token, mean of the 256 patch tokens) of `last_hidden_state`
  (final LayerNorm applied, apply_layernorm=true; no register tokens) -> 2 x 1536 = 3072-d.
Weights are loaded in fp16 (~2.3 GB) and run under embed.py's fp16 autocast.
"""
import numpy as np
import torch
from transformers import AutoModel

NAME = "midnight"
HF_ID = "kaiko-ai/midnight"
LICENSE = "mit"
INPUT_PX = 224

_MEAN = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
_STD = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)


def build():
    model = AutoModel.from_pretrained(HF_ID, dtype=torch.float16, attn_implementation="sdpa")
    model = model.eval().cuda()

    def preprocess(tile: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(tile, copy=True)).permute(2, 0, 1).float() / 255.0
        return (x - _MEAN) / _STD

    return model, preprocess


def embed(model, batch: torch.Tensor) -> np.ndarray:
    h = model(pixel_values=batch.half()).last_hidden_state.float()  # (N, 1 + 256, 1536)
    return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1).float().cpu().numpy()
