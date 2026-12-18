# MetalStudio

Native macOS 27 app for FLiTo image-to-3D generation — pure Swift + MLX Swift, no Python at runtime.

> **Research use only.** FLiTo weights are licensed under Apple's Machine Learning Research Model
> License (non-commercial, research purposes only). MetalStudio does not bundle weights; it downloads
> and converts them on your machine from Apple's Hugging Face release.

## Status

Milestone **M1** — pure-Swift engine runs end to end (1-step / 4-step MF-init IMF engine).

| Piece | Status |
|---|---|
| DiT-IMF velocity model (`FlitoEngine`) | ✅ cos 0.99997 vs reference golden |
| SpatialDinov2 + DINOv2 conditioning | ✅ cos 0.999986 |
| GaussianDecoderXv + voxelized attention + postprocess | ✅ xyz cos 1.0, all params 0.9999+ |
| Voxel decoder (SSLatentDecoder) + TRELLIS sparse-structure decoder | ✅ occ logits cos 0.999997 |
| End-to-end pipeline + PLY writer (`flito-cli generate`) | ✅ ~5.9 s (debug) on M5 Pro, PLY byte layout matches reference |
| Flow-matching DiT (`flito_4step_dmdinit`, teacher) | ⏳ next |
| Native preprocessing (Vision mask, crop, resize) | ⏳ next |
| DesignSystem · App (SwiftUI, Liquid Glass) · MetalSplatter viewport | ⏳ |

## Repo layout

```
Packages/FlitoEngine/   MLX Swift port of Apple's lito.mlx inference path + tests
tools/                  dev-only Python: convert_weights.py, capture_fixtures.py
Fixtures/               golden fixtures (gitignored, regenerated)
weights/                converted safetensors (gitignored, regenerated)
.reference/ml-flito/    Apple's reference checkout (gitignored)
```

## Dev setup

```bash
# reference env (dev-only; not needed by the app)
cd .reference/ml-flito && pixi install -e infer --locked && pixi run --as-is -e infer post-install
# convert a checkpoint to MLX safetensors
pixi run --as-is -e infer python ../../tools/convert_weights.py \
    --checkpoint /Users/dblab/Development/hub/apple-flito/flito_1step.ckpt --out ../../weights/flito_1step
# capture golden fixtures
pixi run --as-is -e infer python ../../tools/capture_fixtures.py \
    --checkpoint /Users/dblab/Development/hub/apple-flito/flito_1step.ckpt --out ../../Fixtures/golden_1step
# Swift tests
cd Packages/FlitoEngine && swift test
```

## Licenses

- App code: TBD (open source)
- FLiTo weights: Apple ML Research Model License — research only, not redistributed here
- MetalSplatter (planned viewport): MIT · MLX Swift: MIT
