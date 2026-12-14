"""DINOv2 ViT-S/14 (facebook/dinov2-small), natural-image floor (same backbone as the BioKind
thumbnail baseline). Tile embedding = CLS token of last_hidden_state (after the final LayerNorm),
384-d, as the model card recommends ("a linear layer on top of the [CLS] token").

Preprocessing follows the card's BitImageProcessor (rescale 1/255, ImageNet mean/std) but skips its
resize-256 + center-crop-224 step: tiles are already 224x224, and cropping would shrink the fixed
112 um field of view. 224 / 14 = 16x16 patches (position embeddings interpolated from 518 by HF).
"""
import numpy as np
import torch
from transformers import AutoModel

NAME = "dinov2_s"
HF_ID = "facebook/dinov2-small"
REVISION = "main"
LICENSE = "apache-2.0"
INPUT_PX = 224

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def build():
    model = AutoModel.from_pretrained(HF_ID, revision=REVISION).eval().cuda()

    def preprocess(tile: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(tile, copy=True)).permute(2, 0, 1).float() / 255.0
        return (x - _MEAN) / _STD

    return model, preprocess


def embed(model, batch: torch.Tensor) -> np.ndarray:
    out = model(pixel_values=batch)
    return out.last_hidden_state[:, 0].float().cpu().numpy()
