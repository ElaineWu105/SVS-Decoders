# Source and license notices

This repository extracts the SVS detection heads from a surgical video research project.
It contains modified portions of the SurgMotion probing code and Meta model utilities.

* The research checkout of [SurgMotion](https://github.com/CAIR-HKISI/SurgMotion) included
  `evals/foundation_phase_probing/export_region_cache.py`,
  `train_temporal_pooler_predictor.py` and `train_temporal_predictor.py`.
  The accompanying [Apache License 2.0](licenses/Apache-2.0.txt) is reproduced here.
  The standalone adaptation separates feature pooling, model construction, supervision and inference.
  It adds input validation, per-instance experimental controls and the corrected decoder rotation.
* The MLP and rotary utility in `svs_decoders/attention.py` derive from
  `src/models/utils/modules.py`. Copyright (c) Meta Platforms, Inc. and affiliates.
  Their [MIT license](licenses/MIT-Meta.txt) is included. The rotary implementation here
  assigns a single angle to both channels of each adjacent pair.
* The Gate, TCN and AF implementations, ablation controls and event decoder are adapted
  from the SVS experiments. The code has been reorganized to remove dataset access,
  environment-specific imports and the dependency on a compiled Soft-NMS extension.

The upstream notices apply to their respective portions. No additional distribution
license is granted here for project-specific research code, data or model weights.
