import SwiftUI
import AppKit
import MetalKit
import FlitoEngine

/// What the viewport should display.
public enum SplatSource: Equatable {
    case none
    case cloud(GaussianCloud, id: UUID)
    case ply(URL)

    public static func == (lhs: SplatSource, rhs: SplatSource) -> Bool {
        switch (lhs, rhs) {
        case (.none, .none): return true
        case let (.cloud(_, a), .cloud(_, b)): return a == b
        case let (.ply(a), .ply(b)): return a == b
        default: return false
        }
    }
}

/// SwiftUI wrapper around the Metal Gaussian-splat viewport.
/// The Metal view is transparent (alpha 0 clear) so the SwiftUI content-layer backdrop shows through.
public struct SplatViewportView: NSViewRepresentable {
    public var source: SplatSource
    public var autoRotate: Bool
    public var resetToken: Int
    public var viewMode: SplatViewMode

    public init(source: SplatSource, autoRotate: Bool = false, resetToken: Int = 0,
                viewMode: SplatViewMode = .standard) {
        self.source = source
        self.autoRotate = autoRotate
        self.resetToken = resetToken
        self.viewMode = viewMode
    }

    public func makeCoordinator() -> Coordinator { Coordinator() }

    public final class Coordinator {
        var renderer: SplatSceneRenderer?
        var lastSource: SplatSource = .none
        var lastResetToken: Int = 0
        var lastAutoRotate: Bool = false
        var lastViewMode: SplatViewMode = .standard
    }

    public func makeNSView(context: Context) -> SplatMTKView {
        let view = SplatMTKView(frame: .zero, device: MTLCreateSystemDefaultDevice())
        view.colorPixelFormat = .bgra8Unorm_srgb
        view.depthStencilPixelFormat = .depth32Float
        view.sampleCount = 1
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        view.framebufferOnly = true
        view.preferredFramesPerSecond = 60
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        if let renderer = SplatSceneRenderer(view: view) {
            view.delegate = renderer
            view.renderer = renderer
            context.coordinator.renderer = renderer
        }
        return view
    }

    public func updateNSView(_ nsView: SplatMTKView, context: Context) {
        guard let renderer = context.coordinator.renderer else { return }
        if context.coordinator.lastSource != source {
            context.coordinator.lastSource = source
            renderer.setSource(source)
        }
        if context.coordinator.lastAutoRotate != autoRotate {
            context.coordinator.lastAutoRotate = autoRotate
            renderer.autoRotate = autoRotate
        }
        if context.coordinator.lastResetToken != resetToken {
            context.coordinator.lastResetToken = resetToken
            renderer.resetCamera()
        }
        if context.coordinator.lastViewMode != viewMode {
            context.coordinator.lastViewMode = viewMode
            renderer.setViewMode(viewMode)
        }
    }
}

/// MTKView subclass: transparent, first-responder, orbit/zoom gestures.
public final class SplatMTKView: MTKView {
    var renderer: SplatSceneRenderer?
    private var lastDragPoint: NSPoint?

    public override var isOpaque: Bool { false }
    public override var acceptsFirstResponder: Bool { true }

    public override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        wantsLayer = true
        layer?.isOpaque = false
        layer?.backgroundColor = NSColor.clear.cgColor
    }

    public override func mouseDown(with event: NSEvent) {
        lastDragPoint = event.locationInWindow
        window?.makeFirstResponder(self)
    }

    public override func mouseDragged(with event: NSEvent) {
        let p = event.locationInWindow
        if let last = lastDragPoint {
            renderer?.orbit(dx: Float(p.x - last.x), dy: Float(p.y - last.y))
        }
        lastDragPoint = p
    }

    public override func mouseUp(with event: NSEvent) {
        lastDragPoint = nil
    }

    // Right-drag pans the model in the view plane.
    public override func rightMouseDown(with event: NSEvent) {
        lastDragPoint = event.locationInWindow
        window?.makeFirstResponder(self)
    }

    public override func rightMouseDragged(with event: NSEvent) {
        let p = event.locationInWindow
        if let last = lastDragPoint {
            renderer?.pan(dx: Float(p.x - last.x), dy: Float(p.y - last.y))
        }
        lastDragPoint = p
    }

    public override func rightMouseUp(with event: NSEvent) {
        lastDragPoint = nil
    }

    public override func menu(for event: NSEvent) -> NSMenu? { nil }

    public override func scrollWheel(with event: NSEvent) {
        renderer?.zoom(delta: Float(event.scrollingDeltaY) * (event.hasPreciseScrollingDeltas ? 0.004 : 0.08))
    }

    public override func magnify(with event: NSEvent) {
        renderer?.zoom(delta: Float(event.magnification))
    }

    public override func resetCursorRects() {
        addCursorRect(bounds, cursor: .openHand)
    }
}
