import SwiftUI

// MARK: - Studio backdrop (content layer)

/// The hero backdrop behind the 3D viewport: deep charcoal gradient with a soft studio glow.
/// Content layer only — controls float above it as Liquid Glass.
public struct StudioBackdrop: View {
    public init() {}

    public var body: some View {
        ZStack {
            LinearGradient(
                colors: [Tokens.Palette.canvasTop, Tokens.Palette.canvasMid, Tokens.Palette.canvasBottom],
                startPoint: .top, endPoint: .bottom)
            RadialGradient(
                colors: [Tokens.Palette.halo.opacity(0.22), Tokens.Palette.halo.opacity(0.0)],
                center: .center, startRadius: 10, endRadius: 420)
                .blendMode(.plusLighter)
            RadialGradient(
                colors: [Tokens.Palette.warmHalo.opacity(0.10), .clear],
                center: UnitPoint(x: 0.78, y: 0.22), startRadius: 0, endRadius: 320)
                .blendMode(.screen)
        }
        .ignoresSafeArea()
    }
}

// MARK: - Content-layer card (standard material, never Liquid Glass)

/// Content-layer panel: standard material + hairline stroke. Concentric with `radius`.
public struct StageCard<Content: View>: View {
    public var radius: CGFloat
    public var padding: CGFloat
    let content: Content

    public init(radius: CGFloat = Tokens.Radius.lg, padding: CGFloat = Tokens.Spacing.md,
                @ViewBuilder content: () -> Content) {
        self.radius = radius
        self.padding = padding
        self.content = content()
    }

    public var body: some View {
        content
            .padding(padding)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: radius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .strokeBorder(Tokens.Palette.stageStroke, lineWidth: 0.5)
            )
    }
}

// MARK: - Floating Liquid Glass container for custom controls

/// Groups floating controls in a `GlassEffectContainer` so the system can blend/morph them.
/// Use only over the content layer (viewport), sparingly, for the primary actions.
public struct FloatingGlassGroup<Content: View>: View {
    public var spacing: CGFloat
    let content: Content

    public init(spacing: CGFloat = Tokens.Spacing.sm, @ViewBuilder content: () -> Content) {
        self.spacing = spacing
        self.content = content()
    }

    public var body: some View {
        GlassEffectContainer(spacing: spacing) {
            content
        }
    }
}

/// A custom floating glass chip: label + optional icon, `.regular` glass, interactive.
public struct GlassChip: View {
    public var title: String
    public var systemImage: String?
    public var tint: Color?

    public init(_ title: String, systemImage: String? = nil, tint: Color? = nil) {
        self.title = title
        self.systemImage = systemImage
        self.tint = tint
    }

    public var body: some View {
        HStack(spacing: Tokens.Spacing.xs) {
            if let systemImage { Image(systemName: systemImage) }
            Text(title).font(.callout.weight(.medium))
        }
        .padding(.horizontal, Tokens.Spacing.md)
        .padding(.vertical, Tokens.Spacing.xs + 2)
        .glassEffect(.regular.interactive(), in: .capsule)
    }
}

// MARK: - Small typographic helpers

public struct StatCell: View {
    public var label: String
    public var value: String
    public var systemImage: String?

    public init(_ label: String, value: String, systemImage: String? = nil) {
        self.label = label
        self.value = value
        self.systemImage = systemImage
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 4) {
                if let systemImage {
                    Image(systemName: systemImage).font(.caption2).foregroundStyle(.secondary)
                }
                Text(label)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Text(value)
                .font(.system(.callout, design: .monospaced).weight(.medium))
                .foregroundStyle(.primary)
                .contentTransition(.numericText())
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// Section header used inside inspectors / panels (HIG: secondary, small, uppercase optional).
public struct StageSectionHeader: View {
    public var title: String
    public var systemImage: String?
    public init(_ title: String, systemImage: String? = nil) {
        self.title = title
        self.systemImage = systemImage
    }
    public var body: some View {
        HStack(spacing: 6) {
            if let systemImage {
                Image(systemName: systemImage).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            }
            Text(title)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)
        }
    }
}

// MARK: - Accessibility-aware animation helper

/// Returns nil animation when Reduce Motion is enabled (HIG: replace motion with state change).
public struct MotionGate<Content: View>: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    public var animation: Animation
    let content: (Animation?) -> Content

    public init(_ animation: Animation = Tokens.Motion.standard, @ViewBuilder content: @escaping (Animation?) -> Content) {
        self.animation = animation
        self.content = content
    }

    public var body: some View {
        content(reduceMotion ? nil : animation)
    }
}
