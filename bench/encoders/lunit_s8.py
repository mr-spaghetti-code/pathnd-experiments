"""Lunit DINO ViT-S/8 (Kang et al., CVPR 2023, "Benchmarking SSL on diverse pathology datasets"),
timm port 1aurent/vit_small_patch8_224.lunit_dino (ungated; lunit-non-commercial licence).
Normalisation: Lunit stats as used by kaiko-ai/eva (src/eva/vision/models/networks/backbones/pathology/lunit.py; the upstream Lunit README gives none) (mean 0.70322989, 0.53606487,
0.66096631; std 0.21716536, 0.26081574, 0.20723464). The 224 tile is fed directly (no 0.9 centre crop,
to keep the 112 um field). Embedding = CLS token (global_pool='token'), 384-d."""
import numpy as np, torch, timm

NAME = "lunit_s8"
HF_ID = "1aurent/vit_small_patch8_224.lunit_dino"
LICENSE = "other: lunit-non-commercial"
INPUT_PX = 224
_MEAN = torch.tensor([0.70322989, 0.53606487, 0.66096631]).view(3, 1, 1)
_STD = torch.tensor([0.21716536, 0.26081574, 0.20723464]).view(3, 1, 1)


def build():
    model = timm.create_model("hf-hub:" + HF_ID, pretrained=True, num_classes=0).eval().cuda()

    def preprocess(tile):
        x = torch.from_numpy(np.array(tile, copy=True)).permute(2, 0, 1).float() / 255.0
        return (x - _MEAN) / _STD
    return model, preprocess


def embed(model, batch):
    return model(batch).float().cpu().numpy()
