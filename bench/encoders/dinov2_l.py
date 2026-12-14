"""DINOv2 ViT-L/14 (facebook/dinov2-large), natural-image self-supervised baseline.

Embedding = pooler_output of transformers Dinov2Model = final-LayerNorm'd CLS token (1024-d),
as the model card recommends ("a linear layer on top of the [CLS] token").
Deviation from the HF preprocessor (resize shortest edge 256 + centre crop 224): NOT applied,
because it would shrink the fixed 112 um field of view to ~87.5%. The 224x224 tile is fed directly
(224 = 16x16 patches of 14 px), with the processor's ImageNet mean/std and 1/255 rescale.
"""
import numpy as np
import torch
from transformers import AutoModel

NAME = "dinov2_l"
HF_ID = "facebook/dinov2-large"
LICENSE = "apache-2.0"
INPUT_PX = 224

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def build():
    model = AutoModel.from_pretrained(HF_ID, use_safetensors=True).eval().cuda()

    def preprocess(tile: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(tile, copy=True)).permute(2, 0, 1).float() / 255.0
        return (x - _MEAN) / _STD

    return model, preprocess


def embed(model, batch: torch.Tensor) -> np.ndarray:
    return model(pixel_values=batch).pooler_output.float().cpu().numpy()
