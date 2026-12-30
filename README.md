# SVS bleeding detection heads

Five PyTorch heads classify frozen video features and produce one bleeding score per second.
The package also includes the nine decoder controls, training losses, and offline event
decoding used in the 64-second comparison. [中文实现详解](docs/implementation_zh.md) · [Figure PDF](docs/decoders.pdf)

![Gate, Local and RoPE from patch features to bleeding scores](docs/decoders.png)

## Training logs

[Full SVS, V-JEPA 2.1, 64 seconds](experiments/full_svs_64s/) includes per-epoch training loss,
validation event AP, selected checkpoints, test metrics and a three-policy checkpoint comparison.
The [log checker](experiments/full_svs_64s/check_logs.py) runs without the private dataset.

## Quick start

From the repository root, use a Python environment with PyTorch and NumPy.
The example uses random inputs and random weights. It checks the interface only.

```bash
python -m pip install -e .
python example.py
python -m unittest discover -s tests -v
```

```python
import torch
from svs_decoders import build_decoder, spatial_pool, per_second_scores, decode_events

# One 64 s window. Each of its four clips gives eight maps of 196 tokens.
patches = torch.randn(4, 8, 196, 1024)
regions = spatial_pool(patches, grid=4).reshape(1, 32, 16, 1024)
model = build_decoder("local", seconds=64).eval()
with torch.inference_mode():
    native = model(regions)
    scores = per_second_scores(native)  # [1, 64]
events = decode_events(scores[0].numpy())  # [N, 3], start, exclusive end, confidence
```

For real inference concatenate the scores of consecutive windows **within each video**,
trim padded seconds, then call `decode_events` once per video. Use a 1-D boolean
`scorable` mask to exclude invalid seconds and split runs. For the smoothing ablation
pass `smooth=False`. Local peaks, the 70% relative boundary rule and Gaussian Soft-NMS
remain enabled. The resulting candidates are ranked. An alarm threshold is calibrated separately.

The input shape is `[batch, seconds // 2, regions, 1024]`. Supported windows are 32 and
64 seconds. A cache of 16 regions per step is already spatially pooled. Only call
`spatial_pool` on a square patch grid. Refit the head when changing the grid size.

## Native outputs at 64 seconds

| Factory name | Pooling | Subsequent processing | Native output | Parameters |
|---|---|---|---|---:|
| `local` | Per-step 16-head cross-attention and residual MLP | LayerNorm, linear | [B, 32, 2] class logits | 12,601,346 |
| `gate` | Per-step gated sum | LayerNorm, linear | [B, 64] binary logits | 131,843 |
| `rope` | Causal rotary cross-attention and residual MLP | Absolute time embeddings, six causal Transformer layers, linear | [B, 32, 2] class logits | 24,048,514 |
| `tcn` | As in Gate | Four dilated convolution blocks, linear | [B, 64] binary logits | 396,035 |
| `af` | As in Gate | Three resolutions of local self-attention and convolution | 64, 32 and 16 logits with left/right distances | 529,415 |

For Gate, TCN and AF the model returns a list of `(logits, distances)` pairs. Gate and
TCN each have one pair with `distances=None`. The two outputs of their final linear
layer index consecutive seconds. For Local and RoPE they index background and bleeding.
The latter heads use the maximum binary label within each pair of seconds. At evaluation
the reported pipeline rounds logits to five decimals before softmax and repeats the
positive probability twice. Use `archive_rounding=False` for differentiable probabilities.

## Model files and controls

* [Spatial averaging](svs_decoders/features.py) and [factory, score conversion](svs_decoders/model.py)
* [Local, RoPE and the temporal classifier](svs_decoders/attention.py)
* [Gate, TCN and AF](svs_decoders/gated.py)
* [Focal losses and AF supervision](svs_decoders/losses.py)
* [Peak-based event decoding](svs_decoders/events.py)

Use `build_decoder(name)` with one of these controls to change one part of the detector.
Train each variant separately on the same windows.

| Name | Intervention |
|---|---|
| `mean0` | Average the raw regions, then normalize and linearly classify |
| `flats` | Local with identical keys, preserving learned value projections and MLP |
| `uniform` | Gate with equal spatial weights |
| `point6` | Local plus six layers restricted to the current step |
| `local6` | Local plus six causal layers with access to past steps |
| `rotary0` | Rotary attention pooling with a linear readout |
| `plain6` | Causal spatiotemporal pooling without rotation, retaining learned absolute time embeddings in the trunk |
| `center` | TCN using only the central tap in each convolution |
| `diag` | AF with diagonal self-attention, retaining temporal pooling and convolutions |

## Training interface

```python
from svs_decoders import attention_weights, decoder_loss

# labels and plan_labels contain binary labels for fully scorable training windows.
# weights = attention_weights(plan_labels)  # compute once from the sampled plan
# loss = decoder_loss(model(x), labels, weights=weights)  # Local or RoPE
# loss = decoder_loss(model(x), labels)  # Gate or TCN
# loss = decoder_loss(model(x), labels, distances=distances)  # AF
```

AF uses distances from the center of each second to the original event start and end,
in seconds, with zeros for background. Regression participates in training and in
the original checkpoint selection. In the unified evaluation, only classification
scores enter the 70% event decoder. Save the factory name, window length and rotary
version along with the state dictionary. A legacy rotary checkpoint has compatible
tensor shapes but applies a different transformation. The `rope` head uses the corrected
adjacent-pair rotation. For a matching raw state dictionary load with
`model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)`.

## Scope

This is a standalone research implementation. No videos, annotations, feature caches,
trained weights, split manifests or private training infrastructure are included.
The causal masks apply to decoder inputs. Frozen features can use a whole 16-frame clip,
and the event decoder uses future scores. This pipeline is for offline review.
See [source and license notices](NOTICE.md). The optional drawing script uses Matplotlib.
