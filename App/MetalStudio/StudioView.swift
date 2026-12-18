import SwiftUI
import AppKit
import DesignSystem
import SplatViewport

struct StudioView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var isDropTargeted = false

    /// True when the inspector is hidden: the on-plane glass controls (Import / Generate / Export)
    /// reveal so every action keeps exactly one home (inspector when shown, plane when hidden).
    var controlsOnPlane: Bool

    var body: some View {
        ZStack {
            // The studio backdrop is the window's container background, so the glass sidebar and
            // inspector float over the same scene (macOS 27 edge-to-edge Liquid Glass).
            SplatViewportView(source: model.splatSource, autoRotate: model.autoRotate,
                              resetToken: model.resetToken, viewMode: model.viewMode)
                .ignoresSafeArea()
                .accessibilityLabel(model.hasResult ? "3D viewport with \(model.lastGaussians) gaussian splats" : "3D viewport, empty")
            if !model.hasResult && !model.isGenerating {
                EmptyStudioView(controlsOnPlane: controlsOnPlane)
                    .transition(.opacity)
            }
            if model.isGenerating {
                GeneratingOverlay()
                    .transition(.opacity)
            }
        }
        .animation(reduceMotion ? nil : Tokens.Motion.standard, value: model.hasResult)
        .animation(reduceMotion ? nil : Tokens.Motion.quick, value: model.isGenerating)
        .overlay(alignment: .bottom) {
            BottomBar(controlsOnPlane: controlsOnPlane)
        }
        .overlay {
            if isDropTargeted {
                ZStack {
                    Rectangle()
                        .strokeBorder(Color.accentColor.opacity(0.9), lineWidth: 3)
                        .background(Color.accentColor.opacity(0.06))
                    HStack(spacing: 8) {
                        Image(systemName: "photo.badge.arrow.down")
                        Text("Drop image to import").font(.headline)
                    }
                    .padding(.horizontal, 22)
                    .padding(.vertical, 14)
                    .glassEffect(.regular, in: .capsule)
                }
                .allowsHitTesting(false)
                .accessibilityHidden(true)
                .transition(.opacity)
            }
        }
        .animation(reduceMotion ? nil : Tokens.Motion.quick, value: isDropTargeted)
        .dropDestination(for: URL.self) { urls, _ in
            guard let url = urls.first(where: { $0.isFileURL }) else { return false }
            model.importImage(url: url)
            return true
        } isTargeted: { isDropTargeted = $0 }
    }
}

// MARK: - Empty state (content layer, text on backdrop + one glass button)

struct EmptyStudioView: View {
    @Environment(AppModel.self) private var model
    var controlsOnPlane: Bool

    var body: some View {
        VStack(spacing: Tokens.Spacing.xl) {
            if let preview = model.inputPreview {
                // Image loaded, waiting for generation: show the cutout preview only.
                Image(nsImage: preview)
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: 320, maxHeight: 320)
                    .clipShape(RoundedRectangle(cornerRadius: Tokens.Radius.xl, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: Tokens.Radius.xl, style: .continuous)
                            .strokeBorder(.white.opacity(0.10), lineWidth: 0.5)
                    )
                    .shadow(color: .black.opacity(0.45), radius: 28, y: 14)
                VStack(spacing: 6) {
                    Text("Ready to generate")
                        .font(.title2.weight(.semibold))
                    Text(controlsOnPlane ? "Use Generate below." : "Press ⌘↩ or use Generate in the inspector.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            } else {
                ZStack {
                    Circle()
                        .fill(Tokens.Palette.halo.opacity(0.35))
                        .frame(width: 150, height: 150)
                        .blur(radius: 38)
                    Image(systemName: "cube.transparent")
                        .font(.system(size: 66, weight: .ultraLight))
                        .foregroundStyle(.white.opacity(0.92))
                }
                VStack(spacing: 10) {
                    Text("Turn an image into 3D.")
                        .font(.system(size: 38, weight: .semibold))
                        .tracking(-0.6)
                    Text("Drop a photo anywhere, or paste from the clipboard.\nEverything runs locally on this Mac.")
                        .font(.title3)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .lineSpacing(3)
                }
                if model.models.isEmpty {
                    VStack(spacing: 8) {
                        Button { model.showModelManager = true } label: {
                            Label("Set Up Models…", systemImage: "arrow.down.circle")
                                .padding(.horizontal, 8)
                        }
                        .buttonStyle(.glassProminent)
                        .controlSize(.large)
                        Text("Download the FLiTo weights (research use only) to start generating 3D.")
                            .font(.caption)
                            .foregroundStyle(.tertiary)
                    }
                    if !controlsOnPlane {
                        Button { model.importImagePanel() } label: {
                            Label("Choose Image…", systemImage: "photo.on.rectangle")
                        }
                        .buttonStyle(.glass)
                        .controlSize(.large)
                        .keyboardShortcut("o", modifiers: .command)
                    }
                } else if !controlsOnPlane {
                    Button { model.importImagePanel() } label: {
                        Label("Choose Image…", systemImage: "photo.on.rectangle")
                            .padding(.horizontal, 8)
                    }
                    .buttonStyle(.glassProminent)
                    .controlSize(.large)
                    .keyboardShortcut("o", modifiers: .command)
                }
            }
        }
        .padding(48)
    }
}

// MARK: - Floating bottom bar (Liquid Glass)
// One row at bottom center: [Import · Generate] (only when the inspector is hidden) ·
// Reset View (icon only) · view-mode bubble switcher · [Export] (only when the inspector is hidden).

struct BottomBar: View {
    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    var controlsOnPlane: Bool

    var body: some View {
        if controlsOnPlane || model.hasResult {
            FloatingGlassGroup(spacing: 12) {
                HStack(spacing: 12) {
                    if controlsOnPlane {
                        Button { model.importImagePanel() } label: {
                            Label("Import", systemImage: "photo")
                        }
                        .buttonStyle(.glass)
                        .controlSize(.large)
                        .help("Import an image (⌘O)")

                        Button { model.generate() } label: {
                            Label(model.hasResult ? "Regenerate" : "Generate", systemImage: "sparkles")
                        }
                        .buttonStyle(.glassProminent)
                        .controlSize(.large)
                        .disabled(model.inputImage == nil || model.isGenerating)
                        .help("Generate 3D (⌘↩)")
                    }

                    if model.hasResult {
                        Button { model.resetToken += 1 } label: {
                            Image(systemName: "viewfinder")
                                .font(.system(size: 16, weight: .medium))
                        }
                        .buttonStyle(.glass)
                        .controlSize(.large)
                        .help("Reset the camera (⌘0)")
                        .accessibilityLabel("Reset View")

                        if !model.isGenerating {
                            ViewModeSwitcher()
                                .transition(.opacity)
                        }
                    }

                    if controlsOnPlane {
                        Menu {
                            Button("Export PLY…") { model.exportPLYPanel() }
                            Button("Export Mesh (GLB)…") { model.exportGLBPanel() }
                                .disabled(!model.hasMesh)
                        } label: {
                            Label("Export", systemImage: "square.and.arrow.up")
                        }
                        .menuStyle(.button)
                        .buttonStyle(.glass)
                        .controlSize(.large)
                        .disabled(!model.hasResult)
                        .help("Export PLY (⌘E) or mesh GLB (⇧⌘E)")
                    }
                }
            }
            .animation(reduceMotion ? nil : Tokens.Motion.quick, value: model.hasResult)
            .animation(reduceMotion ? nil : Tokens.Motion.quick, value: model.isGenerating)
            .padding(.bottom, 22)
        }
    }
}

// MARK: - Generating overlay

struct GeneratingOverlay: View {
    @Environment(AppModel.self) private var model
    @State private var startedAt = Date()

    var body: some View {
        TimelineView(.periodic(from: startedAt, by: 0.2)) { context in
            let elapsed = max(0, context.date.timeIntervalSince(startedAt))
            VStack(spacing: 14) {
                ProgressView()
                    .controlSize(.large)
                VStack(spacing: 4) {
                    Text(model.stageTitle)
                        .font(.headline)
                        .contentTransition(.opacity)
                    Text(model.stageDetail)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Text(String(format: "%.1f s", elapsed))
                    .font(.system(.caption, design: .monospaced).weight(.medium))
                    .foregroundStyle(.tertiary)
                    .contentTransition(.numericText())
            }
            .padding(.horizontal, 36)
            .padding(.vertical, 24)
            .frame(minWidth: 330)
        }
        .onAppear { startedAt = Date() }
        .glassEffect(.regular, in: .rect(cornerRadius: 26, style: .continuous))
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Generating: \(model.stageTitle)")
    }
}


// MARK: - View mode bubble switcher (Liquid Glass segmented control)

extension SplatViewMode {
    var title: String {
        switch self {
        case .standard: return "Shaded"
        case .clay: return "Clay"
        case .points: return "Points"
        }
    }
    var systemImage: String {
        switch self {
        case .standard: return "cube.transparent"
        case .clay: return "paintbrush.pointed"
        case .points: return "square.grid.3x3"
        }
    }
}

/// Glass capsule with a sliding bubble thumb that switches the viewport between Shaded, Clay and Points.
struct ViewModeSwitcher: View {
    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var bubble

    var body: some View {
        HStack(spacing: 2) {
            ForEach(SplatViewMode.allCases, id: \.self) { mode in
                let selected = model.viewMode == mode
                Button {
                    guard model.viewMode != mode else { return }
                    withAnimation(reduceMotion ? nil : Tokens.Motion.quick) { model.viewMode = mode }
                } label: {
                    Label(mode.title, systemImage: mode.systemImage)
                        .font(.callout.weight(.medium))
                        .foregroundStyle(selected ? .primary : .secondary)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 7)
                        .background {
                            if selected {
                                Capsule(style: .continuous)
                                    .fill(.white.opacity(0.16))
                                    .overlay(
                                        Capsule(style: .continuous)
                                            .strokeBorder(.white.opacity(0.20), lineWidth: 0.5)
                                    )
                                    .shadow(color: .black.opacity(0.25), radius: 4, y: 1)
                                    .matchedGeometryEffect(id: "bubble", in: bubble)
                            }
                        }
                        .contentShape(Capsule(style: .continuous))
                }
                .buttonStyle(.plain)
                .accessibilityLabel(mode.title)
                .accessibilityAddTraits(selected ? [.isButton, .isSelected] : .isButton)
            }
        }
        .padding(4)
        .glassEffect(.regular, in: .capsule)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("View mode")
    }
}
