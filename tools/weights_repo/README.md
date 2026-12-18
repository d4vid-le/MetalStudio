---
license: other
license_name: apple-machine-learning-research-model-license
license_link: LICENSE_APPLE_ML_RESEARCH_MODEL_LICENSE.txt
tags:
  - image-to-3d
  - 3d-gaussian-splatting
  - mlx
  - flito
---

# MetalStudio — FLiTo MLX weights (Model Derivatives)

> **Research use only.** These files are **Model Derivatives** of Apple's FLiTo / LiTo models and are
> licensed under the **Apple Machine Learning Research Model License Agreement** (see
> `LICENSE_APPLE_ML_RESEARCH_MODEL_LICENSE.txt`). Research purposes only — no commercial use, no
> product development. "Apple Machine Learning Research Model is licensed under the Apple Machine
> Learning Research Model License Agreement."

## Modification disclosure

Converted from Apple's original PyTorch checkpoints (`apple/FLiTo` on Hugging Face) into MLX
safetensors + `manifest.json` for use with [MetalStudio](https://github.com/d4vid-le/MetalStudio), a
native macOS 27 SwiftUI front end. The conversion is a **format change only** (weight layout/key
remapping for MLX; no numerical changes to the learned weights). Each `manifest.json` records the
source checkpoint name and SHA-256, the sampler recipe, default sampling settings and architecture
parameters.

## Contents

| Folder | Source checkpoint | Size | Notes |
|---|---|---|---|
| `flito_1step/` | `flito_1step.ckpt` | ~5.3 GB | FLiTo 1-step (MeanFlow) — fastest |
| `flito_4step_mfinit/` | `flito_4step_mfinit.ckpt` | ~5.3 GB | FLiTo 4-step, MeanFlow init |
| `flito_4step_dmdinit/` | `flito_4step_dmdinit.ckpt` | ~4.8 GB | FLiTo 4-step, DMD init (flow matching) |
| `flito_teacher_fm/` | `flito_teacher_fm.ckpt` | ~4.8 GB | LiTo flow-matching teacher (25 Heun steps, CFG 3.0 — slow) |

Each folder contains: `manifest.json`, `velocity_estimator.safetensors`, `spatial_dino.safetensors`,
`gaussian_decoder.safetensors`, `voxel_decoder.safetensors`, `sparse_structure_decoder.safetensors`,
`mesh_decoder.safetensors` (SDF mesh / GLB export).

## How to use

- **In the app:** MetalStudio → *Manage Models…* → accept the license → *Download weights*.
- **Manually:** place the folders in `~/Library/Application Support/MetalStudio/weights/` (or choose
  that folder in MetalStudio's Model Manager).
- **Convert yourself:** run `tools/convert_weights.py` from the MetalStudio repository against the
  original checkpoints from [apple/FLiTo](https://huggingface.co/apple/FLiTo).

## Credits

Original models: FLiTo / LiTo by Apple (apple-aiml-research/ml-flito, apple/ml-lito). MetalStudio is
an independent open-source project and is not affiliated with or endorsed by Apple Inc.
