"""NeuroFM (MountSinaiCompPath/neuroFM_HE20x): neuropathology ViT-L/14 (DINOv2 recipe), 1024-d.

Follows the model card: vit_large(img_size=224, patch_size=14, init_values=1e-5,
ffn_layer='swiglufused', block_chunks=4, qkv/proj/ffn bias), ImageNet mean/std, tile embedding =
model(x) = head(x_norm_clstoken) with head = Identity, i.e. the final-LayerNorm CLS token.
The architecture file is the repo's own vision_transformer.py (byte-identical copy in
neurostage/models/neuroFM_HE20x, imported read-only); it needs the `dinov2` package
(facebookresearch/dinov2 @ 7764ea0, installed --no-deps) plus omegaconf, fvcore, xformers.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

NAME = "neurofm"
HF_ID = "MountSinaiCompPath/neuroFM_HE20x"
LICENSE = "cc-by-nc-sa-4.0"
INPUT_PX = 224
ARCH_DIR = Path("/path/to/pathnd/neurostage/models/neuroFM_HE20x")  # read-only

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def build():
    if str(ARCH_DIR) not in sys.path:
        sys.path.insert(0, str(ARCH_DIR))
    import vision_transformer as vt

    model = vt.__dict__["vit_large"](img_size=224, patch_size=14, init_values=1.0e-05,
                                     ffn_layer="swiglufused", block_chunks=4,
                                     qkv_bias=True, proj_bias=True, ffn_bias=True)
    sd = torch.load(hf_hub_download(HF_ID, "pytorch_model.bin"), map_location="cpu")
    sd = {k.removeprefix("encoder."): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing, f"missing keys: {missing[:5]}"
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    model = model.eval().cuda()

    def preprocess(tile: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(tile, copy=True)).permute(2, 0, 1).float() / 255.0
        return (x - _MEAN) / _STD

    return model, preprocess


def embed(model, batch: torch.Tensor) -> np.ndarray:
    return model(batch).float().cpu().numpy()  # (N, 1024) final-norm CLS token
