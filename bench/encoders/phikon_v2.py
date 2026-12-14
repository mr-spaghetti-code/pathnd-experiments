"""Phikon-v2 (Owkin): ViT-L/16 pretrained with DINOv2 on PANCAN-XL (450M 20x H&E tiles).

Model card (https://huggingface.co/owkin/phikon-v2, not gated, checked 2026-12-05):
  AutoModel.from_pretrained("owkin/phikon-v2"); features = outputs.last_hidden_state[:, 0, :]
  i.e. the CLS token after the final layernorm, 1024-d.
Preprocessing = the repo's BitImageProcessor: resize shortest edge 224 (bicubic) + center crop 224,
rescale 1/255, ImageNet mean/std. For our 224x224 tiles resize/crop are identities, so
preprocess = /255 then ImageNet normalisation.
"""
import numpy as np
import torch
from transformers import AutoModel

NAME = "phikon_v2"
HF_ID = "owkin/phikon-v2"
LICENSE = "other (Owkin non-commercial licence, LICENSE.pdf in the repo)"
INPUT_PX = 224
EMBEDDING = "last_hidden_state[:, 0, :] (CLS token after final layernorm), 1024-d"

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def build():
    model = AutoModel.from_pretrained(HF_ID, attn_implementation="sdpa").eval().cuda()

    def preprocess(tile: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(tile, copy=True)).permute(2, 0, 1).float() / 255.0
        return (x - _MEAN) / _STD

    return model, preprocess


def embed(model, batch: torch.Tensor) -> np.ndarray:
    out = model(pixel_values=batch)
    return out.last_hidden_state[:, 0, :].float().cpu().numpy()
