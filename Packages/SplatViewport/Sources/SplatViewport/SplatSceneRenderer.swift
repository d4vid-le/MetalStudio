import Foundation
import Metal
import MetalKit
import simd
import MLX
import MetalSplatter
import SplatIO
import FlitoEngine

private let fovYDegrees: Float = 36

/// FLiTo's generated world frame is Z-up: +Z is image-up (height), +Y is image-right, +X is depth
/// (the canonical front view is from +X with up +Z — Apple's web viewer converts this with a -90° X
/// rotation and starts its camera on +X). This cyclic permutation maps the photo's right to +X,
/// up to +Y and the viewer to +Z, so our default camera (from +Z) shows the result upright, facing
/// the viewer exactly like the input photo.
private let worldToDisplay = simd_float4x4(columns: (
    SIMD4<Float>(0, 0, 1, 0),
    SIMD4<Float>(1, 0, 0, 0),
    SIMD4<Float>(0, 1, 0, 0),
    SIMD4<Float>(0, 0, 0, 1)
))

@MainActor
public final class SplatSceneRenderer: NSObject, MTKViewDelegate {
    public let device: MTLDevice
    private let commandQueue: MTLCommandQueue
    private weak var view: MTKView?
    private let splat: SplatRenderer?
    private let inFlight = DispatchSemaphore(value: 3)

    // Camera (orbit around `target`)
    private var target = SIMD3<Float>(0, 0, 0)
    private var homeTarget = SIMD3<Float>(0, 0, 0)
    private var framingRadius: Float = 1.0
    private var zoomFactor: Float = 1.0
    private var yaw: Float = 0.42
    private var pitch: Float = 0.14
    public var autoRotate: Bool = false
    private var lastFrameTime: CFTimeInterval = CACurrentMediaTime()
    private var hasContent = false

    // Loading
    private var loadTask: Task<Void, Never>?
    private var loadGeneration = 0
    public private(set) var splatCount: Int = 0

    public init?(view: MTKView) {
        guard let device = view.device, let queue = device.makeCommandQueue() else { return nil }
        self.device = device
        self.commandQueue = queue
        self.view = view
        do {
            self.splat = try SplatRenderer(
                device: device,
                colorFormat: view.colorPixelFormat,
                depthFormat: view.depthStencilPixelFormat,
                sampleCount: view.sampleCount,
                maxViewCount: 1,
                maxSimultaneousRenders: 3,
                clearColor: MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0))
        } catch {
            NSLog("MetalSplatter init failed: \(error)")
            return nil
        }
        super.init()
    }

    // MARK: Camera controls

    public func orbit(dx: Float, dy: Float) {
        yaw -= dx * 0.008
        pitch = max(-1.45, min(1.45, pitch + dy * 0.008))
    }

    public func zoom(delta: Float) {
        let factor = exp(-delta)
        zoomFactor = max(0.35, min(3.0, zoomFactor * factor))
    }

    public func resetCamera() {
        yaw = 0.42
        pitch = 0.14
        zoomFactor = 1.0
        target = homeTarget
    }

    /// Right-drag pan: moves the orbit target in the camera's screen plane so the model follows the cursor.
    /// `dx`/`dy` are in view points (positive dx = right, positive dy = up).
    public func pan(dx: Float, dy: Float) {
        guard let view else { return }
        let fovY = fovYDegrees * .pi / 180
        let drawable = view.drawableSize
        let aspect = Float(drawable.width / max(1, drawable.height))
        let fit = framingRadius / tan(fovY * 0.5) * 1.18 / min(1, aspect)
        let distance = fit * zoomFactor
        let viewHeightPoints = Float(max(1, view.bounds.height))
        let worldPerPoint = 2 * distance * tan(fovY * 0.5) / viewHeightPoints
        // Camera basis in display space for the current orbit angles
        let f = simd_normalize(-SIMD3<Float>(cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw)))
        let s = simd_normalize(simd_cross(f, SIMD3<Float>(0, 1, 0)))
        let u = simd_cross(s, f)
        target = target - s * (dx * worldPerPoint) - u * (dy * worldPerPoint)
    }

    // MARK: Loading

    public func setSource(_ source: SplatSource) {
        loadTask?.cancel()
        loadGeneration += 1
        let gen = loadGeneration
        switch source {
        case .none:
            hasContent = false
            splatCount = 0
            let s = splat
            loadTask = Task { await s?.removeAllChunks() }
        case .ply(let url):
            loadTask = Task { [weak self] in
                guard let self else { return }
                do {
                    let reader = try AutodetectSceneReader(url)
                    let points = try await reader.readAll()
                    if Task.isCancelled { return }
                    try await self.install(points: points, generation: gen)
                } catch {
                    NSLog("Failed to load PLY \(url.lastPathComponent): \(error)")
                }
            }
        case .cloud(let cloud, _):
            loadTask = Task { [weak self] in
                guard let self else { return }
                let points = await Task.detached(priority: .userInitiated) {
                    Self.splatPoints(from: cloud)
                }.value
                if Task.isCancelled { return }
                do { try await self.install(points: points, generation: gen) }
                catch { NSLog("Failed to install cloud: \(error)") }
            }
        }
    }

    private func install(points: [SplatPoint], generation: Int) async throws {
        guard generation == loadGeneration else { return }
        guard let splat else { return }
        // Bounds -> camera framing (bounding sphere)
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for p in points {
            lo = simd_min(lo, p.position)
            hi = simd_max(hi, p.position)
        }
        let center = (lo + hi) * 0.5
        let extent = simd_length(hi - lo)
        let radius = max(0.05, extent * 0.5)
        let chunk = try SplatChunk(device: device, from: points)
        guard generation == loadGeneration else { return }
        await splat.removeAllChunks()
        guard generation == loadGeneration else { return }
        _ = await splat.addChunk(chunk)
        guard generation == loadGeneration else { return }
        let c4 = worldToDisplay * SIMD4<Float>(center, 1)
        self.target = SIMD3<Float>(c4.x, c4.y, c4.z)
        self.homeTarget = self.target
        self.framingRadius = radius
        self.zoomFactor = 1.0
        self.splatCount = points.count
        self.hasContent = true
    }

    nonisolated static func splatPoints(from cloud: GaussianCloud) -> [SplatPoint] {
        eval(cloud.xyz, cloud.quaternion, cloud.scaling, cloud.opacity, cloud.rgbSH)
        let n = cloud.count
        let xyz: [Float] = cloud.xyz.asArray(Float.self)
        let quat: [Float] = cloud.quaternion.asArray(Float.self)
        let scale: [Float] = cloud.scaling.asArray(Float.self)
        let opacity: [Float] = cloud.opacity.asArray(Float.self)
        let sh: [Float] = cloud.rgbSH.asArray(Float.self)  // (n, 16, 3)
        var points = [SplatPoint]()
        points.reserveCapacity(n)
        for i in 0..<n {
            let pos = SIMD3<Float>(xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2])
            // Model quaternion is real-part-first (w, x, y, z), matching MetalSplatter / 3DGS PLY convention.
            let rot = simd_quatf(ix: quat[i * 4 + 1], iy: quat[i * 4 + 2], iz: quat[i * 4 + 3], r: quat[i * 4])
            let sc = SIMD3<Float>(scale[i * 3], scale[i * 3 + 1], scale[i * 3 + 2])
            var coeffs = [SIMD3<Float>]()
            coeffs.reserveCapacity(16)
            let base = i * 48
            for k in 0..<16 {
                coeffs.append(SIMD3<Float>(sh[base + k * 3], sh[base + k * 3 + 1], sh[base + k * 3 + 2]))
            }
            points.append(SplatPoint(
                position: pos,
                color: .sphericalHarmonicFloat(coeffs),
                opacity: .linearFloat(opacity[i]),
                scale: .linearFloat(sc),
                rotation: rot))
        }
        return points
    }

    // MARK: MTKViewDelegate

    public func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    public func draw(in view: MTKView) {
        guard let splat, splat.isReadyToRender, hasContent else { return }
        guard let drawable = view.currentDrawable else { return }
        let size = view.drawableSize
        guard size.width > 1, size.height > 1 else { return }

        let now = CACurrentMediaTime()
        let dt = Float(min(0.1, now - lastFrameTime))
        lastFrameTime = now
        if autoRotate { yaw += dt * 0.45 }

        _ = inFlight.wait(timeout: .distantFuture)
        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            inFlight.signal()
            return
        }

        let aspect = Float(size.width / size.height)
        let fovY = fovYDegrees * .pi / 180
        // Fit the bounding sphere inside the narrower field of view, with a comfortable margin.
        let fit = framingRadius / tan(fovY * 0.5) * 1.18 / min(1, aspect)
        let distance = fit * zoomFactor
        let eye = target + distance * SIMD3<Float>(
            cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw))
        let viewMatrix = lookAt(eye: eye, center: target, up: SIMD3<Float>(0, 1, 0)) * worldToDisplay
        let projection = perspective(fovY: fovY, aspect: aspect, near: max(0.01, distance - framingRadius * 2), far: distance + framingRadius * 4)
        let vp = MTLViewport(originX: 0, originY: 0, width: Double(size.width), height: Double(size.height), znear: 0, zfar: 1)
        let desc = SplatRenderer.ViewportDescriptor(
            viewport: vp, projectionMatrix: projection, viewMatrix: viewMatrix,
            screenSize: SIMD2(Int(size.width), Int(size.height)))

        var didRender = false
        do {
            didRender = try splat.render(
                viewports: [desc], colorTexture: drawable.texture, colorStoreAction: .store,
                depthTexture: view.depthStencilTexture, rasterizationRateMap: nil,
                renderTargetArrayLength: 0, to: commandBuffer)
        } catch {
            NSLog("Splat render failed: \(error)")
        }
        if didRender { commandBuffer.present(drawable) }
        commandBuffer.addCompletedHandler { [inFlight] _ in inFlight.signal() }
        commandBuffer.commit()
    }
}

// MARK: - Matrix helpers

private func lookAt(eye: SIMD3<Float>, center: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
    let f = simd_normalize(center - eye)
    let s = simd_normalize(simd_cross(f, up))
    let u = simd_cross(s, f)
    return simd_float4x4(columns: (
        SIMD4<Float>(s.x, u.x, -f.x, 0),
        SIMD4<Float>(s.y, u.y, -f.y, 0),
        SIMD4<Float>(s.z, u.z, -f.z, 0),
        SIMD4<Float>(-simd_dot(s, eye), -simd_dot(u, eye), simd_dot(f, eye), 1)
    ))
}

private func perspective(fovY: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
    let ys = 1 / tan(fovY * 0.5)
    let xs = ys / aspect
    let zs = far / (near - far)
    return simd_float4x4(columns: (
        SIMD4<Float>(xs, 0, 0, 0),
        SIMD4<Float>(0, ys, 0, 0),
        SIMD4<Float>(0, 0, zs, -1),
        SIMD4<Float>(0, 0, zs * near, 0)
    ))
}
