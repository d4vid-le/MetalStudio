import SwiftUI
import AppKit
import DesignSystem
import SplatViewport

struct StudioView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var isDropTargeted = false

    var body: some View {
        ZStack {
            // The studio backdrop is the window's container background, so the glass sidebar and
            // inspector float over the same scene (macOS 27 edge-to-edge Liquid Glass).
            SplatViewportView(source: model.splatSource, autoRotate: model.autoRotate, resetToken: model.resetToken)
                .ignoresSafeArea()
                .accessibilityLabel(model.hasResult ? "3D viewport with \(model.lastGaussians) gaussian splats" : "3D viewport, empty")
            if !model.hasResult && !model.isGenerating {
                EmptyStudioView(isDropTargeted: isDropTargeted)
                    .transition(.opacity)
            }
            if model.isGenerating {
                GeneratingOverlay()
                    .transition(.opacity)
            }
        }
        .animation(reduceMotion ? nil : Tokens.Motion.standard, value: model.hasResult)
        .animation(reduceMotion ? nil : Tokens.Motion.quick, value: model.isGenerating)
        .overlay(alignment: .topLeading) { InputChip() }
        .overlay(alignment: .topTrailing) { ResultChip() }
        .overlay(alignment: .bottom) { FloatingControlBar() }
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

// MARK: - Empty state (content layer, text on backdrop + glass buttons)

struct EmptyStudioView: View {
    @Environment(AppModel.self) private var model
    var isDropTargeted: Bool

    var body: some View {
        VStack(spacing: Tokens.Spacing.xl) {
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
            HStack(spacing: 14) {
                Button { model.importImagePanel() } label: {
                    Label("Choose Image…", systemImage: "photo.on.rectangle")
                        .padding(.horizontal, 8)
                }
                .buttonStyle(.glassProminent)
                .controlSize(.large)
                .keyboardShortcut("o", modifiers: .command)

                if model.inputImage != nil {
                    Button { model.generate() } label: {
                        Label("Generate 3D", systemImage: "sparkles")
                            .padding(.horizontal, 8)
                    }
                    .buttonStyle(.glass)
                    .controlSize(.large)
                }
            }
            if let m = model.selectedModel {
                Label("\(m.displayName) · \(m.tagline)", systemImage: "cpu")
                    .font(.footnote)
                    .foregroundStyle(.tertiary)
            } else {
                Button { model.showModelManager = true } label: {
                    Label("No converted weights found — open Model Manager", systemImage: "exclamationmark.triangle")
                        .font(.footnote)
                }
                .buttonStyle(.plain)
                .foregroundStyle(.tertiary)
            }
        }
        .padding(48)
    }
}

// MARK: - Floating input chip (top-leading)

struct InputChip: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        if let preview = model.inputPreview, !model.isGenerating {
            HStack(spacing: 10) {
                Image(nsImage: preview)
                    .resizable()
                    .scaledToFill()
                    .frame(width: 38, height: 38)
                    .background(Color.black.opacity(0.25))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                VStack(alignment: .leading, spacing: 1) {
                    Text(model.inputName ?? "Input image")
                        .font(.callout.weight(.semibold))
                        .lineLimit(1)
                    Text("518 × 518 · straight RGBA")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.leading, 6)
            .padding(.trailing, 14)
            .padding(.vertical, 6)
            .glassEffect(.regular, in: .rect(cornerRadius: 19, style: .continuous))
            .padding(Tokens.Spacing.md)
            .accessibilityElement(children: .combine)
            .accessibilityLabel("Input image \(model.inputName ?? "")")
        }
    }
}

// MARK: - Result chip (top-trailing)

struct ResultChip: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        if model.hasResult && !model.isGenerating {
            HStack(spacing: 6) {
                Image(systemName: "sparkles")
                Text("\(model.lastGaussians.formatted()) splats")
                Text("·").foregroundStyle(.tertiary)
                Text(String(format: "%.1f s", model.lastTotalSeconds)).monospacedDigit()
            }
            .font(.callout.weight(.medium))
            .padding(.horizontal, Tokens.Spacing.md)
            .padding(.vertical, Tokens.Spacing.xs + 2)
            .glassEffect(.regular, in: .capsule)
            .padding(Tokens.Spacing.md)
            .accessibilityElement(children: .combine)
        }
    }
}

// MARK: - Floating bottom control bar (Liquid Glass)

struct FloatingControlBar: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        FloatingGlassGroup(spacing: 12) {
            HStack(spacing: 12) {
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

                if model.hasResult {
                    Button { model.resetToken += 1 } label: {
                        Label("Reset View", systemImage: "viewfinder")
                    }
                    .buttonStyle(.glass)
                    .controlSize(.large)
                    .help("Reset the camera (⌘0)")

                    Button { model.exportPLYPanel() } label: {
                        Label("Export", systemImage: "square.and.arrow.up")
                    }
                    .buttonStyle(.glass)
                    .controlSize(.large)
                    .help("Export PLY (⌘E)")
                }
            }
        }
        .padding(.bottom, 22)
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
