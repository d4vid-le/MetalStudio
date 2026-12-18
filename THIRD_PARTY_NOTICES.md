# Third-party notices

MetalStudio's own source code is licensed under the MIT License (see `LICENSE`). That license
covers the source code only — it does **not** cover the FLiTo / LiTo model weights or any
derivatives of them, which are distributed by Apple under the Apple Machine Learning Research Model
License Agreement (research purposes only; see
`tools/weights_repo/LICENSE_APPLE_ML_RESEARCH_MODEL_LICENSE.txt`). MetalStudio does not bundle
model weights.

It builds on the following open-source software and research models. Their licenses apply to their
respective parts.

## Swift packages (linked into the app)

| Package | Version | License | Copyright |
|---|---|---|---|
| [MetalSplatter](https://github.com/scier/MetalSplatter) | 1.0.1 | MIT | © 2026 Sean Cier |
| [mlx-swift](https://github.com/ml-explore/mlx-swift) | 0.33.1 | MIT | © 2023 ml-explore |
| [spz-swift](https://github.com/scier/spz-swift) | 2.1.0 | MIT | © 2024 Niantic Labs (Swift port © 2026 Sean Cier) |
| [swift-numerics](https://github.com/apple/swift-numerics) | 1.1.1 | Apache-2.0 | © Apple Inc. |
| [swift-argument-parser](https://github.com/apple/swift-argument-parser) | 1.8.2 | Apache-2.0 | © Apple Inc. |

MIT and Apache-2.0 license texts are available at the links above. The packages are resolved by
Swift Package Manager (see `MetalStudio.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved`).

## Algorithms ported into FlitoEngine

- **FlexiCubes** (NVIDIA, Apache-2.0) — the dual marching-cubes mesh extraction tables in
  `FlexiCubesTables.swift` and algorithm in `FlexiCubes.swift` follow NVIDIA FlexiCubes as vendored
  by Microsoft TRELLIS (`trellis/representations/mesh/flexicubes`) and Apple's `ml-flito`
  (`integrations/trellis/representations/mesh/cube2mesh_box.py`).
- **Apple ml-flito** (Apple Machine Learning Research Model License, research use only) — the SDF
  mesh decoder (`MeshDecoder_v2` + `sparse_mesh_head`), box FlexiCubes extraction, Gaussian vertex
  colour baking and GLB writer are Swift ports of `lito/models/sdf_mesh.py`,
  `lito/models/sparse_mesh_head.py`, `lito/models/point_decoder.py` and
  `lito/integrations/trellis/representations/mesh/*`.

## Research models and weights

- **FLiTo / LiTo** — image-to-3D Gaussian splatting models by Apple
  ([apple/FLiTo](https://huggingface.co/apple/FLiTo), [apple/ml-flito](https://github.com/apple/ml-flito)).
  The weights, and any converted **Model Derivatives** (the MLX safetensors published separately on
  Hugging Face for in-app download), are licensed under the **Apple Machine Learning Research Model
  License Agreement** — **research purposes only, non-commercial**. They are **not** covered by
  MetalStudio's MIT license and are **not** bundled in this repository or app.
  A copy of the license is at `tools/weights_repo/LICENSE_APPLE_ML_RESEARCH_MODEL_LICENSE.txt`.
- MetalStudio is an independent open-source project and is **not affiliated with, endorsed by, or
  sponsored by Apple Inc.** "Apple", "Mac", "macOS", "Metal", and "Vision" are trademarks of Apple Inc.

## Conversion disclosure (weights published on Hugging Face)

The converted weights hosted at `dbdbdb1/metalstudio-flito-mlx` are **Model Derivatives** of
Apple's FLiTo checkpoints. The conversion is a **format change only**: Apple's original PyTorch
checkpoints are remapped into MLX safetensors + a `manifest.json` for the Swift engine, with no
changes to the learned parameters. Each manifest records the source checkpoint name and SHA-256.
The conversion script is `tools/convert_weights.py`.
