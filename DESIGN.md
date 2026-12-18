# MetalStudio Design System

MetalStudio follows Apple's **Liquid Glass** design language as refined for **macOS 27** (WWDC26), and the
Human Interface Guidelines (2026). Tokens live in `Packages/DesignSystem/Sources/DesignSystem/DesignTokens.swift`;
components in `Components.swift`. This document maps every token to its HIG rule.

## Principles (HIG, 2026)

1. **Glass is a functional layer.** Liquid Glass is reserved for controls and navigation floating above
   content: the toolbar (system), the floating bottom control bar, the input/result chips, the generating
   overlay. Content-layer surfaces (inspector cards, library rows, the studio backdrop) use standard
   materials or solid colors — never `glassEffect`.
2. **System components first.** Toolbar, sidebar, inspector, forms, toggles, pickers and buttons use native
   SwiftUI chrome, which adopts the refined macOS 27 Liquid Glass automatically (diffusion, darkened edge,
   brighter speculars, user opacity slider).
3. **Regular, not clear.** Every custom glass surface uses `.regular` (adaptive legibility). `.clear` is not
   used anywhere; the studio backdrop is dark enough that clear glass would not add value.
4. **Tint sparingly.** Only the single primary action per surface is tinted (`.glassProminent` with the
   app's warm-orange accent): *Choose Image…* in the empty state, *Generate* in the control bar and
   inspector. All secondary controls are neutral glass.
5. **Grouped glass.** Related floating controls live in a `GlassEffectContainer` (`FloatingGlassGroup`) so
   the system can blend and morph them. Never stack glass on glass.
6. **Concentric geometry.** `innerRadius = outerRadius − padding` (`Tokens.Radius.concentric`).
   Standalone controls are capsules; floating chips use continuous rounded rectangles.
7. **Edge-to-edge artwork.** The studio backdrop fills the detail column and uses
   `backgroundExtensionEffect()` so the glass sidebar reads as floating over the scene. The Metal viewport
   clears to alpha 0 and composites over the SwiftUI content layer.
8. **Accessibility.** Reduce Motion disables the state animations (`MotionGate` / `accessibilityReduceMotion`);
   Dynamic Type via system text styles; VoiceOver labels on chips and the generating overlay; interactive
   controls are real `Button`s with `.glass` styles; contrast verified on the dark backdrop.

## Tokens

| Token group | Values | Notes |
|---|---|---|
| `Spacing` | `4 · 8 · 12 · 16 · 20 · 24 · 32 · 48` | 4 pt grid |
| `Radius` | `sm 10 · md 16 · lg 20 · xl 26 · sheet 32`, capsule | concentric helper `outer − padding` |
| `Motion` | `quick` snappy 0.22 s · `standard` smooth 0.36 s · `gentle` smooth 0.55 s | gated by Reduce Motion |
| `Palette` | `canvasTop #16181D`, `canvasMid #0E0F13`, `canvasBottom #07080A`, `halo` cool blue, `warmHalo` orange | content layer only; no color on glass |
| `Layout` | sidebar 220–320 (ideal 252), inspector 286–380 (ideal 308), window min 1040×700, default 1280×820 | |
| Accent | sRGB `#FF7A2F` / dark `#FF8B3D` | used by `.glassProminent` primary actions only |
| Type | SF Pro system styles (title/title3/headline/callout/caption), SF Mono for timings & seeds | Dynamic Type |

## Component inventory

- `StudioBackdrop` — dark charcoal gradient + blue studio halo + warm rim (content layer).
- `StageCard` — `.regularMaterial` card with hairline stroke (content layer, never glass).
- `FloatingGlassGroup` — `GlassEffectContainer` wrapper for floating controls.
- `GlassChip` — `.glassEffect(.regular.interactive(), in: .capsule)` label chip.
- `StatCell`, `StageSectionHeader` — inspector typography helpers.
- `MotionGate` — Reduce Motion gate.
- App-level: `BottomBar` (single glass row), `ViewModeSwitcher` (glass capsule + sliding fill thumb),
  `GeneratingOverlay` (`.glassEffect(.regular, in: .rect(cornerRadius: 26))`), `EmptyStudioView`
  (shows *Set Up Models…* when no weights are installed; Model Manager opens automatically on first run).

## Viewport bottom bar (2026-12 refinement)

- One row at bottom center inside a `GlassEffectContainer`: `[Import · Generate]` (only when the
  inspector is hidden) · icon-only **Reset View** (`viewfinder`, glass, `.help` + accessibility label) ·
  **view-mode bubble switcher** (Shaded · Clay · Points) · `[Export]` (only when hidden).
- Switcher: glass capsule (`.glassEffect(.regular, in: .capsule)`) with a sliding translucent bubble
  (`matchedGeometryEffect`, fill white 0.16 + hairline stroke — a fill, never glass-on-glass) that
  follows the selection with `Tokens.Motion.quick` and is disabled under Reduce Motion.
- Render modes: Shaded = SH splats; Clay = single neutral albedo + radial-normal key light (matte
  sculpt look, SH0 only); Points = sparse (~4k) monochrome point cloud of splat centers.

## SDF mesh (GLB) export (2026-12 refinement)

- Every generation decodes LiTo's FlexiCubes SDF mesh in the background (`MeshDecoder_v2` → sparse
  upsampling → box FlexiCubes → 8-NN Gaussian colours → glTF 2.0 GLB, Y-up) and saves `mesh.glb`
  beside `output.ply` and `latent.bin` in the library folder.
- Inspector → Result shows a `Mesh  <faces> faces · <verts> verts · GLB` row while ready (or
  `Building mesh (GLB)…` with a small spinner), plus `Export PLY…` · `Export GLB…` · `Reveal`.
- Focus-mode bottom bar: the on-plane Export control is a glass `Menu` with `Export PLY…` and
  `Export Mesh (GLB)…` (⇧⌘E); with the inspector visible the same actions live only in the inspector.
