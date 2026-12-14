# Encoder interface

Every encoder is one file `bench/encoders/<name>.py`. `embed.py --encoder <name>` imports it as
`encoders.<name>`. Only ungated Hugging Face models (no token, no accepted terms) are in scope.

## Required module constants

| name       | type | meaning |
|------------|------|---------|
| `NAME`     | str  | short id, equal to the file name (`<name>`); used for `emb/<name>/` and `logs/embed_<name>.log` |
| `HF_ID`    | str  | Hugging Face repo id (or timm hub id) of the weights, e.g. `"timm/resnet50.a1_in1k"` |
| `LICENSE`  | str  | license of the weights as stated on the model card, e.g. `"apache-2.0"` |
| `INPUT_PX` | int  | side length in pixels the model expects (224 for most ViT/CNN encoders) |

## Required functions

```python
def build() -> tuple[torch.nn.Module, Callable[[np.ndarray], torch.Tensor]]:
    """Load weights and return (model, preprocess).
    model: in eval mode, on CUDA (build() moves it), any dtype that works under fp16 autocast.
    preprocess: maps ONE uint8 numpy RGB tile of shape (INPUT_PX, INPUT_PX, 3) to a float32
                torch tensor (3, INPUT_PX, INPUT_PX), normalised the way the model was trained
                (ImageNet mean/std unless the model card says otherwise). Must be CPU-only and
                picklable-free of CUDA state (it may run in worker threads)."""

def embed(model, batch: torch.Tensor) -> np.ndarray:
    """batch: float tensor (N, 3, INPUT_PX, INPUT_PX) already on CUDA. embed.py calls this inside
    torch.inference_mode() and torch.autocast('cuda', dtype=torch.float16).
    Returns numpy float32 (N, D): one embedding per tile (e.g. CLS token, or pooled features,
    whatever the model card recommends as the tile representation)."""
```

## Tiles

* Tiles are `tile_px = 224` pixels at level 0 of the .svs (0.5016 um/px, ~20x), i.e. a fixed
  112 um field of view; coordinates are level-0 top-left (x, y) from `tiles/<blind_id>.npz`.
* If `INPUT_PX != 224`, `embed.py` resizes the 224x224 RGB tile to INPUT_PX x INPUT_PX
  (PIL bicubic) before calling `preprocess`. The field of view is never changed. So
  `preprocess` always receives an `(INPUT_PX, INPUT_PX, 3)` uint8 array (224x224 for most encoders).

## Output (written by embed.py, not by the encoder)

`emb/<name>/<blind_id>.npz` with
* `feats`: float16 (N, D), rows aligned with `coords`
* `coords`: int64 (N, 2), identical to `tiles/<blind_id>.npz["coords"]`
* `encoder`, `hf_id`: str

## Rules

* No GPU locking inside encoders or embed.py: callers run `flock /tmp/bench_gpu.lock python embed.py ...`.
* Deterministic: no test-time augmentation, no dropout (eval mode).
* Download weights with `huggingface_hub` / `timm` (`hf-hub:` ids). Never log in or accept terms.
* Template: see `encoders/resnet50_imagenet.py` (an ImageNet baseline used to smoke-test embed.py).
