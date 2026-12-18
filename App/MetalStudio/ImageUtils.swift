import AppKit
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

/// Image helpers for import, thumbnails, PNG IO and clipboard.
enum ImageUtils {
    struct RGBA8 {
        var pixels: [UInt8]       // straight-alpha RGBA8, row-major, top-left origin
        var width: Int
        var height: Int
        var hasTransparency: Bool
    }

    /// Draws a CGImage into straight-alpha RGBA8 pixels (un-premultiplies after drawing).
    static func rgba8(from cg: CGImage) -> RGBA8 {
        let w = cg.width, h = cg.height
        var buf = [UInt8](repeating: 0, count: w * h * 4)
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        buf.withUnsafeMutableBytes { ptr in
            if let ctx = CGContext(data: ptr.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                   bytesPerRow: w * 4, space: cs, bitmapInfo: info.rawValue) {
                ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            }
        }
        var out = [UInt8](repeating: 0, count: w * h * 4)
        var hasTransparency = false
        for i in 0..<(w * h) {
            let a = Int(buf[i * 4 + 3])
            if a == 255 {
                out[i * 4 + 0] = buf[i * 4 + 0]
                out[i * 4 + 1] = buf[i * 4 + 1]
                out[i * 4 + 2] = buf[i * 4 + 2]
                out[i * 4 + 3] = 255
            } else {
                hasTransparency = true
                if a > 0 {
                    let af = Float(a)
                    out[i * 4 + 0] = UInt8(min(255, (Float(buf[i * 4 + 0]) * 255.0 / af).rounded()))
                    out[i * 4 + 1] = UInt8(min(255, (Float(buf[i * 4 + 1]) * 255.0 / af).rounded()))
                    out[i * 4 + 2] = UInt8(min(255, (Float(buf[i * 4 + 2]) * 255.0 / af).rounded()))
                    out[i * 4 + 3] = UInt8(a)
                }
            }
        }
        return RGBA8(pixels: out, width: w, height: h, hasTransparency: hasTransparency)
    }

    /// Creates a CGImage from straight-alpha RGBA8 pixels.
    static func cgImage(rgba: [UInt8], width: Int, height: Int) -> CGImage? {
        let data = Data(rgba) as CFData
        guard let provider = CGDataProvider(data: data) else { return nil }
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue)
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: width * 4, space: cs, bitmapInfo: info,
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }

    static func nsImage(from cg: CGImage) -> NSImage {
        NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
    }

    /// Downscaled NSImage thumbnail (aspect fit, maxPixel on the long side).
    static func thumbnail(from cg: CGImage, maxPixel: Int) -> NSImage {
        let w = cg.width, h = cg.height
        let scale = min(1.0, Double(maxPixel) / Double(max(w, h)))
        let tw = max(1, Int(Double(w) * scale)), th = max(1, Int(Double(h) * scale))
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let ctx = CGContext(data: nil, width: tw, height: th, bitsPerComponent: 8, bytesPerRow: tw * 4,
                                  space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else {
            return nsImage(from: cg)
        }
        ctx.interpolationQuality = .high
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: tw, height: th))
        if let out = ctx.makeImage() { return NSImage(cgImage: out, size: NSSize(width: tw, height: th)) }
        return nsImage(from: cg)
    }

    static func pngData(from cg: CGImage) -> Data? {
        let rep = NSBitmapImageRep(cgImage: cg)
        return rep.representation(using: .png, properties: [:])
    }

    static func downscale(_ cg: CGImage, maxPixel: Int) -> CGImage? {
        let w = cg.width, h = cg.height
        let scale = min(1.0, Double(maxPixel) / Double(max(w, h)))
        let tw = max(1, Int(Double(w) * scale)), th = max(1, Int(Double(h) * scale))
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        guard let ctx = CGContext(data: nil, width: tw, height: th, bitsPerComponent: 8, bytesPerRow: tw * 4,
                                  space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return cg }
        ctx.interpolationQuality = .high
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: tw, height: th))
        return ctx.makeImage()
    }

    /// Loads a file as an oriented CGImage (EXIF transform applied).
    static func loadCGImage(url: URL) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 8192,
        ]
        return CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary)
    }

    /// Reads an image from the general pasteboard as a CGImage.
    static func cgImageFromPasteboard() -> CGImage? {
        let pb = NSPasteboard.general
        if let data = pb.data(forType: .png), let src = CGImageSourceCreateWithData(data as CFData, nil),
           let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) {
            return cg
        }
        if let img = NSImage(pasteboard: pb) {
            var rect = CGRect(origin: .zero, size: img.size)
            return img.cgImage(forProposedRect: &rect, context: nil, hints: nil)
        }
        return nil
    }
}
