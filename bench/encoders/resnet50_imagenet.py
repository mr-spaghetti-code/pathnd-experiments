"""Reference encoder / template: ImageNet ResNet-50 (timm), global-average-pooled 2048-d features."""
import numpy as np
import timm
import torch

NAME = "resnet50_imagenet"
HF_ID = "timm/resnet50.a1_in1k"
LICENSE = "apache-2.0"
INPUT_PX = 224

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def build():
    model = timm.create_model("hf-hub:" + HF_ID, pretrained=True, num_classes=0).eval().cuda()

    def preprocess(tile: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.array(tile, copy=True)).permute(2, 0, 1).float() / 255.0
        return (x - _MEAN) / _STD

    return model, preprocess


def embed(model, batch: torch.Tensor) -> np.ndarray:
    return model(batch).float().cpu().numpy()
