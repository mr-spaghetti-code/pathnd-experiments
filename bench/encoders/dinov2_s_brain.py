"""DINOv2-S continued-pretrained on brain IHC tiles (job 1, upgrade/ssl/train_dino.py): final EMA teacher
backbone saved at bench/models/dinov2_s_brain. Same preprocessing and CLS embedding as dinov2_s.py, so
the only difference from dinov2_s is the weights."""
from pathlib import Path
import numpy as np, torch
from transformers import AutoModel

NAME = "dinov2_s_brain"
HF_ID = "local:models/dinov2_s_brain (from facebook/dinov2-small)"
LICENSE = "apache-2.0 (base weights)"
INPUT_PX = 224
_DIR = Path(__file__).resolve().parent.parent / "models" / "dinov2_s_brain"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def build():
    model = AutoModel.from_pretrained(_DIR).eval().cuda()

    def preprocess(tile):
        x = torch.from_numpy(np.array(tile, copy=True)).permute(2, 0, 1).float() / 255.0
        return (x - _MEAN) / _STD
    return model, preprocess


def embed(model, batch):
    return model(pixel_values=batch).last_hidden_state[:, 0].float().cpu().numpy()
