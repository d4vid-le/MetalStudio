# MetalStudio

Native macOS 27 app for FLiTo image-to-3D generation — pure Swift + MLX Swift, no Python at runtime.

> **Research use only.** FLiTo weights are licensed under Apple's Machine Learning Research Model
> License (non-commercial, research purposes only). MetalStudio does not bundle weights; it downloads
> and converts them on your machine from Apple's Hugging Face release.

## Status

Milestones **M0–M4 (v0.1)** — native macOS 27 app running the pure-Swift FLiTo engine end to end.

| Piece | Status |
|---|---|
| Pure-Swift MLX engine (`Packages/FlitoEngine`) | ✅ DiT-IMF (1-step, 4-step MF), flow-matching DiT + CFG + Euler/Heun (4-step DMD), SpatialDinov2, GaussianDecoderXv, SSLatentDecoder, TRELLIS sparse-structure decoder, PLY writer |
| Parity tests vs Apple's reference MLX pipeline | ✅ 10 tests green (see `Packages/FlitoEngine/Tests`) |
| Native preprocessing | ✅ Vision subject mask + crop/pad + alpha-weighted area resize (cos 1.0 vs reference) |
| `flito-cli` | ✅ `info`, `generate` (any image, `--no-bg`, `--no-crop`, `--seed`) |
| DesignSystem (`Packages/DesignSystem`) | ✅ Liquid Glass tokens + components, see `DESIGN.md` |
| SplatViewport (`Packages/SplatViewport`) | ✅ MetalSplatter 1.0.1 wrapper, orbit/zoom camera, transparent over SwiftUI backdrop |
| MetalStudio app (`App/MetalStudio`) | ✅ Studio (viewport, floating glass bar, input/result chips, generating overlay), Library sidebar with PLY reload, Inspector (model picker, options, seed, stats, export), Model Manager, empty state, drag-drop/paste/import, Vision masking |
| SDF mesh decoder + FlexiCubes | ⏳ later |
| Model download manager (HF) | ⏳ converted weights currently come from `tools/convert_weights.py` |

### Build & run the app

```bash
xcodegen generate
xcodebuild -project MetalStudio.xcodeproj -scheme MetalStudio -configuration Debug \
  -derivedDataPath build -destination 'platform=macOS' build
open build/Build/Products/Debug/MetalStudio.app
```

The app looks for converted weights in (in order): `$METALSTUDIO_WEIGHTS_DIR`, the saved folder from
Settings, `~/Library/Application Support/MetalStudio/weights`, or a `weights/` folder near the app bundle
(the repo's `weights/` when built with `-derivedDataPath build`). Convert checkpoints with
`tools/convert_weights.py` first.

Dev/automation hooks: `METALSTUDIO_OPEN_IMAGE=<path>` imports an image at launch,
`METALSTUDIO_AUTOGENERATE=1` starts generation automatically.

## Repo layout

```
project.yml             XcodeGen spec (generates MetalStudio.xcodeproj)
App/MetalStudio/        SwiftUI macOS 27 app (Liquid Glass)
Packages/FlitoEngine/   MLX Swift port of Apple's lito.mlx inference path + tests
Packages/DesignSystem/  Liquid Glass design tokens + components (DESIGN.md)
Packages/SplatViewport/ MetalSplatter wrapper + orbit camera
tools/                  dev-only Python: convert_weights.py, capture_fixtures.py, make_icon.py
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
