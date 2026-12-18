# MetalStudio

**Turn a photo into 3D on your Mac — native macOS 27, Liquid Glass, pure Swift + MLX Swift.**
MetalStudio runs Apple's FLiTo image-to-3D Gaussian-splatting models entirely on-device in Swift.
No Python at runtime, no cloud, no uploads.

![MetalStudio — FLiTo 4-step · DMD init result in Shaded view with the Liquid Glass view-mode switcher](Docs/screenshots/studio-result.png)

<sub>Shown: **FLiTo 4-step · DMD init** on the T-pose photo (230,592 splats, 5.6 s; SDF mesh 220,808 faces).
All screenshots in this README use the DMD model.</sub>

> **Research use only.** FLiTo weights and derivatives are licensed under Apple's
> [Machine Learning Research Model License](tools/weights_repo/LICENSE_APPLE_ML_RESEARCH_MODEL_LICENSE.txt)
> — research purposes only, non-commercial. MetalStudio does not bundle weights; it downloads
> ready-to-use converted weights (or converts Apple's checkpoints) on your machine.
> MetalStudio is an independent open-source project, not affiliated with or endorsed by Apple.

## Screenshots

| Shaded (Gaussian splats) | Clay (matte sculpt) | Points (point cloud) |
|---|---|---|
| ![Shaded](Docs/screenshots/studio-result.png) | ![Clay](Docs/screenshots/clay.png) | ![Points](Docs/screenshots/points.png) |

| Focus mode (on-plane controls) | Model Manager | Empty studio |
|---|---|---|
| ![Focus](Docs/screenshots/focus-mode.png) | ![Models](Docs/screenshots/model-manager.png) | ![Empty](Docs/screenshots/empty-studio.png) |

## What it does

- **Image → 3D in seconds.** FLiTo 1-step generates a colored 3D Gaussian splat cloud in **3.0 s**
  warm on an M5 Pro (2.1 s sampling; first run ~7 s including weight load). Also ships the 4-step
  MF/DMD generators and the LiTo flow-matching teacher (25 Heun steps, CFG 3.0 — highest quality,
  ~2.5 min).
- **Native preprocessing.** Vision foreground masking with edge color decontamination, crop/pad to
  the model's 518 px input, alpha-weighted area resize. Transparent PNGs keep their alpha.
- **Mesh export (GLB).** Every generation also decodes LiTo's FlexiCubes SDF mesh in the background
  (~4 s, pure Swift) with vertex colours baked from the Gaussians and saves `mesh.glb` beside the
  PLY. Export it with *Export GLB…* / ⇧⌘E — glTF 2.0, Y-up, so it imports upright into Blender.
- **Studio viewport.** MetalSplatter renderer with orbit (drag), pan (right-drag), zoom
  (scroll/pinch), turntable (⇧⌘T), Reset View (⌘0), and a Liquid Glass view-mode bubble:
  **Shaded · Clay · Points**.
- **Library.** Every generation is saved locally as a `.ply` (plus input/cutout/thumbnail/metadata)
  and reloads instantly; export any result as PLY.
- **Liquid Glass UI.** Native SwiftUI on macOS 27 with a `GlassEffectContainer` bottom bar, glass
  inspector/sidebar over the window's studio backdrop, Reduce Motion / Reduce Transparency support,
  VoiceOver labels, and full keyboard shortcuts.
- **Bring your own weights.** One-click download of ready-to-use MLX weights in Model Manager, point
  it at a folder of converted weights, or convert Apple's checkpoints yourself with the included
  tool.

## Requirements

- **Apple silicon Mac** (M1 or newer — MLX Swift requires Apple silicon)
- **macOS 27.0 or later**
- **Disk:** ~5.3 GB per model (~4.8 GB for the DMD/teacher models; all four ≈ 20 GB); **Memory:** 16 GB unified memory recommended
- Building from source needs **Xcode 27.3** (macOS 27 SDK) and [XcodeGen](https://github.com/yonaskolb/XcodeGen)

## Install (v1.0.0)

1. Download **`MetalStudio-1.0.0.dmg`** from the [Releases](https://github.com/d4vid-le/MetalStudio/releases) page.
2. Open the DMG and drag **MetalStudio** into *Applications*.
3. **First launch:** the v1.0.0 build is ad-hoc signed (not notarized yet), so macOS Gatekeeper will
   ask you to confirm. **Right-click MetalStudio in Applications → Open → Open**, or run once:
   ```bash
   xattr -dr com.apple.quarantine /Applications/MetalStudio.app
   ```
4. In MetalStudio, open **Set Up Models…** (shown automatically on first launch), tick the
   research-license acknowledgment, and click **Download weights** for *FLiTo 1-step* (~5.3 GB).
   Downloads run in the background and the model becomes selectable as soon as it finishes.
   (No account or Python needed — the app fetches pre-converted MLX weights.)

> **Weights hosting:** the in-app download buttons fetch from the Hugging Face model repo
> [`dbdbdb1/metalstudio-flito-mlx`](https://huggingface.co/dbdbdb1/metalstudio-flito-mlx)
> (Model Derivatives, research-only). If that repo is not published yet, use one of the alternative
> weight sources below.

### Alternative ways to get weights

| Method | How |
|---|---|
| **Download original checkpoint in-app** | Model Manager → *Download original checkpoint* (from [apple/FLiTo](https://huggingface.co/apple/FLiTo)) → convert with the command Model Manager shows (`tools/convert_weights.py`, needs Python only for this step) |
| **Convert yourself** | `python tools/convert_weights.py --checkpoint flito_1step.ckpt --out weights/flito_1step` (needs Apple's [ml-flito](https://github.com/apple/ml-flito) reference env; see *Dev setup*). Also writes `mesh_decoder.safetensors` for GLB export — re-run it on older weight folders to enable meshes |
| **Choose a folder** | Model Manager / Settings → *Choose Folder…* to point at any folder of converted model directories (each with `manifest.json` + `*.safetensors`) |

MetalStudio looks for weights in: `$METALSTUDIO_WEIGHTS_DIR`, the folder saved in Settings, then
`~/Library/Application Support/MetalStudio/weights`.

## Using MetalStudio

- **Import:** drag & drop an image onto the window, paste (⇧⌘V), *Open With* MetalStudio, or ⌘O.
- **Generate:** ⌘↩. *Remove Background* and *Crop to Subject* are on by default; pick a seed or leave
  it blank for 42.
- **Viewport:** drag to orbit, right-drag to pan, scroll/pinch to zoom, ⌘0 resets the camera, ⇧⌘T
  toggles the turntable. The bottom-center bar has an icon-only **Reset View** button and the glass
  **Shaded · Clay · Points** switcher.
- **On-plane controls:** hide the inspector (toolbar button) and the bottom bar reveals
  **Import · Generate · Export** directly on the 3D plane. With the inspector visible, each action
  appears exactly once (in the inspector).
- **Library:** every result is kept in the sidebar; click to reload, right-click to reveal/delete.
- **Export:** ⌘E saves the current `.ply`; **Export GLB…** (⇧⌘E) saves the SDF mesh as a `.glb`
  (also in the focus-mode **Export** menu). Each result folder in
  `~/Library/Application Support/MetalStudio/Library/<id>/` holds `output.ply`, `mesh.glb`,
  `latent.bin`, `input.png`, `cutout.png`, `thumb.png` and `meta.json`.
- **Mesh (GLB):** LiTo tokens → the checkpoint's mesh decoder (`MeshDecoder_v2`) → sparse 4×
  upsampling to a 256³ SDF → FlexiCubes dual mesh → 8-nearest-Gaussian vertex colours → glTF 2.0
  binary. The mesh is built automatically a few seconds after each generation (the inspector shows
  *Mesh: faces · verts · GLB*); results generated before this feature have no stored tokens — press
  *Regenerate* to get a mesh for them. Import the GLB into Blender with *File → Import → glTF 2.0*
  (it stands upright and faces the front view).

### Models

| Model | Steps | Notes |
|---|---|---|
| **FLiTo 1-step** | 1 | MeanFlow-distilled, fastest — the default |
| **FLiTo 4-step · MF init** | 4 | Euler flow matching, MeanFlow init |
| **FLiTo 4-step · DMD init** | 4 | Euler flow matching, DMD init — best quality/speed balance (cleanest faces & detail) |
| **LiTo FM teacher** | 25 + CFG 3.0 | Heun sampler, highest quality, slow |

### Keyboard shortcuts

| Shortcut | Action |
|---|---|
| ⌘O | Import image |
| ⇧⌘V | Paste image from clipboard |
| ⌘↩ | Generate 3D |
| ⌘E | Export PLY |
| ⇧⌘E | Export mesh (GLB) |
| ⌘0 | Reset camera |
| ⇧⌘T | Toggle turntable |
| ⌘, | Settings |

Dev/automation hooks: `METALSTUDIO_OPEN_IMAGE=<path>`, `METALSTUDIO_AUTOGENERATE=<n>`,
`METALSTUDIO_SHOW_MODELS=1` (or `=0` to suppress the first-run sheet), `METALSTUDIO_FOCUS=1`
(both side panels hidden), `METALSTUDIO_VIEWMODE=clay|points`, `METALSTUDIO_SELECT=<item-uuid-prefix>`
(select a library result at launch), `METALSTUDIO_SELECT_MODEL=<model-id>` (select a model without
persisting it), `METALSTUDIO_WEIGHTS_DIR=<dir>`.

## Performance (Release, M5 Pro, 64 GB)

| Model | Sampling | Total (warm) | Gaussians |
|---|---|---|---|
| FLiTo 1-step | 2.1 s | **3.0 s** | ~531k |
| FLiTo 4-step · DMD init | 5.3 s | **5.8 s** | ~230k |
| LiTo FM teacher | — | **140.8 s** | ~255k–531k |
| SDF mesh → GLB (after sampling) | — | **~3.7 s** | ~110k–285k verts / 210k–570k faces |

First generation includes weight loading (~+4 s for 1-step); the mesh decoder (~306 MB) is loaded
lazily on the first mesh decode. Numbers vary with image and hardware.

## Build from source

```bash
brew install xcodegen
./scripts/build_app.sh            # Debug build (or: release)
open build/Build/Products/Debug/MetalStudio.app
```

`scripts/build_app.sh release` builds an ad-hoc signed Release app and prints the notarization
recipe (needs an Apple Developer ID).

### Engine tests

```bash
cd Packages/FlitoEngine && swift test
```

12 Swift Testing tests cover the engine. Parity tests against golden fixtures captured from Apple's
reference MLX pipeline skip automatically when weights/fixtures are absent (e.g. on CI); the
self-contained tests always run.

### CLI

```bash
swift run --package-path Packages/FlitoEngine flito-cli info --weights weights/flito_1step
swift run --package-path Packages/FlitoEngine flito-cli generate \
    --weights weights/flito_1step --input cutout_518.png --out result.ply \
    --mesh-out result.glb --seed 42
```

`--mesh-out` also writes the SDF mesh as a glTF 2.0 binary (Y-up, vertex colours).

### Dev setup (reference env + conversion + golden fixtures)

```bash
# Apple's reference checkout, used only for dev-time validation (gitignored)
cd .reference/ml-flito && pixi install -e infer --locked && pixi run --as-is -e infer post-install
# convert a checkpoint to MLX safetensors
pixi run --as-is -e infer python ../../tools/convert_weights.py \
    --checkpoint /path/to/flito_1step.ckpt --out ../../weights/flito_1step
# capture golden fixtures
pixi run --as-is -e infer python ../../tools/capture_fixtures.py \
    --checkpoint /path/to/flito_1step.ckpt --out ../../Fixtures/golden_1step
```

### Publishing the converted weights (maintainers)

The converted weights are published to Hugging Face as Model Derivatives under Apple's
research-only license, together with the license text and a modification disclosure
(`tools/weights_repo/`). Use a **write** token:

```bash
export HF_TOKEN=hf_...      # write token for the dbdbdb1 account
python tools/publish_weights.py              # or: --dry-run to preview
```

The script creates `dbdbdb1/metalstudio-flito-mlx` if needed and uploads the four model folders.
MetalStudio's in-app download buttons use that repo (`WeightsHost.repoID` in
`App/MetalStudio/ModelManager.swift`).

## Repo layout

```
project.yml                 XcodeGen spec (generates MetalStudio.xcodeproj)
App/MetalStudio/            SwiftUI macOS 27 app (Liquid Glass, Model Manager, viewport)
Packages/FlitoEngine/       MLX Swift port of Apple's lito.mlx inference path, tests, flito-cli
Packages/DesignSystem/      Liquid Glass design tokens + components (see DESIGN.md)
Packages/SplatViewport/     MetalSplatter wrapper, orbit camera, Shaded / Clay / Points modes
Packages/FlitoEngine/Sources/FlitoEngine/MeshDecoder.swift, FlexiCubes.swift, FlexiCubesTables.swift,
                            MeshPostprocess.swift (SDF mesh → GLB)
tools/                      convert_weights.py, publish_weights.py, capture_fixtures.py,
                            capture_mesh_fixture.py, gen_flexicubes_tables.py, make_icon.py
tools/weights_repo/         README + Apple license for the Hugging Face weights repo
Docs/screenshots/           Screenshots used in this README
scripts/build_app.sh        Debug/Release build helper
Fixtures/, weights/         golden fixtures + converted weights (gitignored, regenerated)
```

## Status & roadmap

- [x] Pure-Swift MLX engine: DiT-IMF (1-step, 4-step MF), flow-matching DiT + CFG + Euler/Heun
      (4-step DMD + teacher), SpatialDINOv2, GaussianDecoderXv, SSLatentDecoder, TRELLIS
      sparse-structure decoder, Gaussian postprocess, PLY writer
- [x] SDF mesh decoder (`MeshDecoder_v2` + sparse upsample) + FlexiCubes → GLB export with
      Gaussian-baked vertex colours (pure Swift, ~4 s, in-app + CLI)
- [x] Native preprocessing (Vision subject mask, edge decontamination, crop/pad, area resize)
- [x] macOS 27 Liquid Glass app: studio, library, inspector, settings, Model Manager, export
- [x] Viewport view modes (Shaded · Clay · Points), orbit/pan/zoom, turntable, Reset View
- [x] Release tooling, CI, screenshots, MIT license, third-party notices
- [ ] Publish converted weights to Hugging Face (`tools/publish_weights.py`) — needs a write token
- [ ] Developer ID signing + notarization (removes the first-launch right-click step; needs an
      Apple Developer account)
- [ ] PBR-textured mesh lane (e.g. Pixal3D) — evaluated, not included: its Python/MLX pipeline needs
      gated DINOv3 weights and 64 GB+ for 1024² PBR output; the native SDF mesh GLB covers Blender export
- [ ] Homebrew cask (`brew install --cask metalstudio`)

## Accessibility

- Every icon-only control has an accessibility label and tooltip (Reset View, viewport, switcher).
- The view-mode switcher exposes button + selected traits; the inspector rows use radio-style
  selection traits.
- Animations respect **Reduce Motion**; glass surfaces sit on `.regular` material over a solid
  studio backdrop, so **Reduce Transparency** keeps controls legible.
- All primary actions are reachable from the menu bar with keyboard shortcuts (see table above).
- Tested with VoiceOver labels; please report any gaps via an issue.

## Licenses & credits

- **MetalStudio source code:** [MIT](LICENSE) © 2026 David Le.
- **FLiTo / LiTo weights and derivatives:** Apple Machine Learning Research Model License —
  research purposes only, non-commercial. Not covered by MIT; not bundled here.
- **Third-party packages:** MetalSplatter (MIT), MLX Swift (MIT), spz-swift (MIT),
  swift-numerics (Apache-2.0), swift-argument-parser (Apache-2.0); FlexiCubes tables/algorithm
  (NVIDIA, Apache-2.0, via TRELLIS). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Original research: Apple's FLiTo / LiTo ([apple/ml-flito](https://github.com/apple/ml-flito),
  [apple/FLiTo](https://huggingface.co/apple/FLiTo)). Not affiliated with Apple Inc.
