import Foundation
import CoreGraphics
import ImageIO
import MLX

/// Minimal RGBA image IO for the CLI and app (ImageIO + CoreGraphics).
public enum RGBAImageIO {
    public enum IOError: Error { case cannotOpen(URL), cannotDecode(URL) }

    public struct LoadedImage {
        public var rgba: [UInt8]      // straight-alpha RGBA8, row-major, top-left origin
        public var cgImage: CGImage   // oriented CGImage
        public var width: Int
        public var height: Int
        public var hasAlpha: Bool     // source has an alpha channel
    }

    /// Loads an image with EXIF orientation applied, into straight-alpha RGBA8 pixels.
    public static func loadStraightRGBA8(url: URL) throws -> LoadedImage {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { throw IOError.cannotOpen(url) }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 8192,
        ]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else {
            throw IOError.cannotDecode(url)
        }
        let w = cg.width, h = cg.height
        var buf = [UInt8](repeating: 0, count: w * h * 4)
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        let ok: Bool = buf.withUnsafeMutableBytes { ptr in
            guard let ctx = CGContext(data: ptr.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                      bytesPerRow: w * 4, space: cs, bitmapInfo: info.rawValue) else { return false }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { throw IOError.cannotDecode(url) }
        // Un-premultiply to straight alpha
        var out = [UInt8](repeating: 0, count: w * h * 4)
        for i in 0..<(w * h) {
            let a = Int(buf[i * 4 + 3])
            if a == 255 {
                out[i * 4 + 0] = buf[i * 4 + 0]
                out[i * 4 + 1] = buf[i * 4 + 1]
                out[i * 4 + 2] = buf[i * 4 + 2]
                out[i * 4 + 3] = 255
            } else if a == 0 {
                out[i * 4 + 0] = 0; out[i * 4 + 1] = 0; out[i * 4 + 2] = 0; out[i * 4 + 3] = 0
            } else {
                let af = Float(a)
                out[i * 4 + 0] = UInt8(min(255, (Float(buf[i * 4 + 0]) * 255.0 / af).rounded()))
                out[i * 4 + 1] = UInt8(min(255, (Float(buf[i * 4 + 1]) * 255.0 / af).rounded()))
                out[i * 4 + 2] = UInt8(min(255, (Float(buf[i * 4 + 2]) * 255.0 / af).rounded()))
                out[i * 4 + 3] = UInt8(a)
            }
        }
        let ai = cg.alphaInfo
        let hasAlpha: Bool
        switch ai {
        case .none, .noneSkipFirst, .noneSkipLast: hasAlpha = false
        default: hasAlpha = true
        }
        return LoadedImage(rgba: out, cgImage: cg, width: w, height: h, hasAlpha: hasAlpha)
    }

    /// Convenience: load straight RGBA as MLX float array (h, w, 4) in [0, 1].
    public static func loadStraightRGBA(url: URL) throws -> (rgba: MLXArray, width: Int, height: Int) {
        let img = try loadStraightRGBA8(url: url)
        var f = [Float](repeating: 0, count: img.rgba.count)
        for i in 0..<img.rgba.count { f[i] = Float(img.rgba[i]) / 255.0 }
        return (MLXArray(f).reshaped(img.height, img.width, 4), img.width, img.height)
    }
}
