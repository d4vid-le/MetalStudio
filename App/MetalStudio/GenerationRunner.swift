import Foundation
import AppKit
import CoreGraphics
import MLX
import FlitoEngine

/// Runs preprocessing + generation + library persistence off the main actor.
enum GenerationRunner {
    struct Input: Sendable {
        var cgImage: CGImage
        var removeBackground: Bool
        var crop: Bool
        var seed: UInt64
        var modelID: String
        var modelName: String
        var condPx: Int
        var libraryDir: URL
    }

    struct Output: @unchecked Sendable {
        var item: LibraryItem
        var cloud: GaussianCloud
        var latent: MLXArray
        var timings: GenerationTimings
        var cutoutImage: CGImage
        var thumbImage: NSImage
    }

    static func run(_ input: Input, pipeline: FlitoPipeline,
                    onStage: @escaping @Sendable (String) -> Void) async throws -> Output {
        onStage("preprocessing")

        // 1. Straight RGBA8 from the source image
        let img = ImageUtils.rgba8(from: input.cgImage)

        // 2. Optional Vision subject mask when the image has no alpha channel
        var extAlpha: [Float]? = nil
        if input.removeBackground && !img.hasTransparency {
            do {
                let m = try await SubjectMask.alphaMask(cgImage: input.cgImage)
                if m.width == img.width && m.height == img.height { extAlpha = m.mask }
            } catch {
                // No subject found (or request failed): fall back to the full image
            }
        }

        // 3. Crop/pad + alpha-weighted resize to 518x518 straight RGBA
        var opts = PreprocessOptions()
        opts.removeBackground = input.removeBackground
        opts.crop = input.crop
        opts.imgResolution = input.condPx
        let rgba = Preprocess.preprocess(rgba: img.pixels, width: img.width, height: img.height,
                                         options: opts, externalAlpha: extAlpha)
        eval(rgba)

        // Cutout preview (518x518 RGBA -> CGImage) for the input chip + library thumbnail
        let rgbaFloats: [Float] = rgba.asArray(Float.self)
        var rgbaU8 = [UInt8](repeating: 0, count: rgbaFloats.count)
        for i in 0..<rgbaFloats.count { rgbaU8[i] = UInt8(max(0, min(255, (rgbaFloats[i] * 255).rounded()))) }
        let cutoutCG = ImageUtils.cgImage(rgba: rgbaU8, width: input.condPx, height: input.condPx) ?? input.cgImage
        let thumb = ImageUtils.thumbnail(from: cutoutCG, maxPixel: 256)

        // 4. Generate
        let result = pipeline.generate(rgba: rgba, seed: input.seed) { stage in
            onStage(stage)
        }

        // 5. Persist library files
        onStage("saving")
        let id = UUID()
        let item = LibraryItem(
            id: id, date: Date(), modelID: input.modelID, modelName: input.modelName,
            cells: result.occupiedCells, gaussians: result.cloud.count,
            samplingSeconds: result.timings.sampling, totalSeconds: result.timings.total, seed: input.seed)
        let folder = input.libraryDir.appendingPathComponent(id.uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try PLYWriter.write(result.cloud, to: folder.appendingPathComponent("output.ply"))
        // Keep the latent tokens (1 MB) so the mesh can be rebuilt without re-running the model.
        let latentFloats: [Float] = result.latent.asArray(Float.self)
        try latentFloats.withUnsafeBufferPointer { buf in
            try Data(buffer: buf).write(to: folder.appendingPathComponent("latent.bin"), options: .atomic)
        }
        if let inputPNG = ImageUtils.pngData(from: input.cgImage) {
            try inputPNG.write(to: folder.appendingPathComponent("input.png"))
        }
        if let cutPNG = ImageUtils.pngData(from: cutoutCG) {
            try cutPNG.write(to: folder.appendingPathComponent("cutout.png"))
        }
        if let thumbCG = cutoutCG.copy(maxPixel: 256), let thumbPNG = ImageUtils.pngData(from: thumbCG) {
            try thumbPNG.write(to: folder.appendingPathComponent("thumb.png"))
        }
        try JSONEncoder().encode(item).write(to: folder.appendingPathComponent("meta.json"))

        return Output(item: item, cloud: result.cloud, latent: result.latent, timings: result.timings,
                      cutoutImage: cutoutCG, thumbImage: thumb)
    }
}

extension CGImage {
    func copy(maxPixel: Int) -> CGImage? {
        let w = width, h = height
        let scale = min(1.0, Double(maxPixel) / Double(max(w, h)))
        let tw = max(1, Int(Double(w) * scale)), th = max(1, Int(Double(h) * scale))
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let ctx = CGContext(data: nil, width: tw, height: th, bitsPerComponent: 8, bytesPerRow: tw * 4,
                                  space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        ctx.interpolationQuality = .high
        ctx.draw(self, in: CGRect(x: 0, y: 0, width: tw, height: th))
        return ctx.makeImage()
    }
}
