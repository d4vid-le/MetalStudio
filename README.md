# MetalStudio

Native macOS 27 app for FLiTo image-to-3D generation — pure Swift + MLX Swift, no Python at runtime.

> **Research use only.** FLiTo weights are licensed under Apple's Machine Learning Research Model
> License (non-commercial, research purposes only). MetalStudio does not bundle weights; it downloads
> and converts them on your machine from Apple's Hugging Face release.

![MetalStudio — studio with result](Docs/screenshots/studio-result.png)

| Empty studio | Vision-masked photo | Model manager |
|---|---|---|
| ![Empty](Docs/screenshots/empty-studio.png) | ![Vision](Docs/screenshots/vision-masked.png) | ![Models](Docs/screenshots/model-manager.png) |

## Status

Milestones **M0–M5 polish (v0.1)** — native macOS 27 app running the pure-Swift FLiTo engine end to end.

| Piece | Status |
|---|---|
| Pure-Swift MLX engine (`Packages/FlitoEngine`) | ✅ DiT-IMF (1-step, 4-step MF), flow-matching DiT + CFG + Euler/Heun (4-step DMD), SpatialDinov2, GaussianDecoderXv, SSLatentDecoder, TRELLIS sparse-structure decoder, PLY writer |
| Parity tests vs Apple's reference MLX pipeline | ✅ 11 tests (skip automatically when weights/fixtures are absent, e.g. on CI) |
| Native preprocessing | ✅ Vision subject mask + edge color decontamination + crop/pad + alpha-weighted area resize |
| `flito-cli` | ✅ `info`, `generate` (any image, `--no-bg`, `--no-crop`, `--seed`) |
| DesignSystem (`Packages/DesignSystem`) | ✅ Liquid Glass tokens + components, see `DESIGN.md` |
| SplatViewport (`Packages/SplatViewport`) | ✅ MetalSplatter 1.0.1 wrapper, orbit/zoom camera, transparent over the window's studio backdrop |
| MetalStudio app (`App/MetalStudio`) | ✅ Studio, Library sidebar (PLY reload), Inspector, Model Manager (HF checkpoint download + convert instructions), Settings, drag-drop / paste / Open With, generating overlay with elapsed time, export |
| Release tooling | ✅ `scripts/build_app.sh [release]` (ad-hoc sign + notarization recipe), `.github/workflows/ci.yml` |
| Performance (Release, M5 Pro) | ✅ 1-step: **3.0 s** total warm (2.1 s sampling) from preprocessed image to 531k splats; first run ~7 s incl. weight load |
| SDF mesh decoder + FlexiCubes (`.glb`) | ⏳ not yet ported |
| Hosted converted weights | ⏳ currently produced locally by `tools/convert_weights.py` |

### Build & run the app

```bash
./scripts/build_app.sh            # Debug build (or: release)
open build/Build/Products/Debug/MetalStudio.app
```

The app looks for converted weights in (in order): `$METALSTUDIO_WEIGHTS_DIR`, the saved folder from
Settings / Model Manager, `~/Library/Application Support/MetalStudio/weights`, or a `weights/` folder near
the app bundle (the repo's `weights/` when built with `-derivedDataPath build`). Convert checkpoints with
`tools/convert_weights.py` first — the in-app **Model Manager** can download the original checkpoints from
Apple's Hugging Face release and gives you the exact convert command.

Viewport controls: drag to orbit, right-drag to pan, scroll/pinch to zoom, ⌘0 resets the camera,
⇧⌘T toggles the turntable. Bottom-center bar: icon-only Reset View · Liquid Glass view-mode bubble
switcher (Standard · Clay · Wireframe). With the inspector hidden, the bar also reveals Import ·
Generate · Export on the 3D plane (when panels are visible those actions live only in the inspector).

Dev/automation hooks: `METALSTUDIO_OPEN_IMAGE=<path>` imports an image at launch,
`METALSTUDIO_AUTOGENERATE=<n>` starts generation automatically (n times), `METALSTUDIO_SHOW_MODELS=1`
opens the Model Manager, `METALSTUDIO_FOCUS=1` launches with both side panels hidden.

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
