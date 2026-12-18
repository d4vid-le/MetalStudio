import Foundation
import CoreGraphics
import ImageIO
import MLX

/// Minimal RGBA image IO for the CLI (ImageIO + CoreGraphics).
public enum RGBAImageIO {
    public enum IOError: Error { case cannotOpen(URL), cannotDecode(URL) }

    /// Loads any image file into straight-alpha RGBA floats in [0, 1] (row-major, top-left origin).
    public static func loadStraightRGBA(url: URL) throws -> (rgba: MLXArray, width: Int, height: Int) {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { throw IOError.cannotOpen(url) }
        guard let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { throw IOError.cannotDecode(url) }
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
        var out = [Float](repeating: 0, count: w * h * 4)
        for i in 0..<(w * h) {
            let a = Float(buf[i * 4 + 3]) / 255.0
            let inv: Float = a > 0 ? 1.0 / a : 0
            // CGContext drew premultiplied; un-premultiply to straight alpha
            out[i * 4 + 0] = min(1, Float(buf[i * 4 + 0]) / 255.0 * inv)
            out[i * 4 + 1] = min(1, Float(buf[i * 4 + 1]) / 255.0 * inv)
            out[i * 4 + 2] = min(1, Float(buf[i * 4 + 2]) / 255.0 * inv)
            out[i * 4 + 3] = a
        }
        return (MLXArray(out).reshaped(h, w, 4), w, h)
    }
}
