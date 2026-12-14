"""Kaiko.ai ViT-L/14 with 4 registers ("Towards large-scale training of pathology foundation models"),
timm port 1aurent/vit_large_patch14_reg4_224.kaiko_ai_towards_large_pathology_fms (ungated;
kaiko-non-commercial licence). Built at img_size=224 (16x16 patches). Normalisation mean=std=0.5 as in
kaiko-ai/towards_large_pathology_fms README (v2.Normalize mean=std=0.5) (the port's config lists ImageNet stats; we follow the original
authors). Embedding = CLS token after final norm (timm global_pool='token'), 1024-d."""
import numpy as np, torch, timm

NAME = "kaiko_l"
HF_ID = "1aurent/vit_large_patch14_reg4_224.kaiko_ai_towards_large_pathology_fms"
LICENSE = "other: kaiko-non-commercial"
INPUT_PX = 224


def build():
    model = timm.create_model("hf-hub:" + HF_ID, pretrained=True, img_size=224, num_classes=0).eval().cuda()

    def preprocess(tile):
        x = torch.from_numpy(np.array(tile, copy=True)).permute(2, 0, 1).float() / 255.0
        return (x - 0.5) / 0.5
    return model, preprocess


def embed(model, batch):
    return model(batch).float().cpu().numpy()
