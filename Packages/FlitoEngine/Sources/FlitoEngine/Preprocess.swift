import Foundation
import CoreGraphics
import CoreVideo
import ImageIO
import Vision
import MLX

/// Options mirroring the reference demo's `preprocess_image` defaults.
public struct PreprocessOptions: Sendable {
    public var crop: Bool = true
    public var removeBackground: Bool = true
    public var fillRatio: Float = 0.8
    public var keepOpticalAxis: Bool = true
    public var imgResolution: Int = 518
    public var alphaThreshold: Float = 0.8
    public var padXRatio: Float = 0.5
    public var padYRatio: Float = 0.5
    /// Replace background-contaminated edge colors with colors estimated from nearby opaque interior pixels.
    public var decontaminate: Bool = true
    public init() {}
}

public struct CropInfo: Sendable, Equatable {
    public var cropX1: Int
    public var cropY1: Int
    public var cropX2: Int
    public var cropY2: Int
    public var padLeft: Int
    public var padRight: Int
    public var padTop: Int
    public var padBottom: Int
}

/// Native preprocessing: subject mask (Vision), crop/pad (`determine_crop_and_pad`),
/// alpha-weighted INTER_AREA resize to 518x518 straight RGBA.
public enum Preprocess {
    // MARK: Crop / pad (port of st_paper_utils.determine_crop_and_pad)

    public static func determineCropAndPad(alpha: [Float], width w: Int, height h: Int,
                                           options: PreprocessOptions) -> CropInfo? {
        var yMin = -1, yMax = -1
        for y in 0..<h {
            let row = y * w
            var any = false
            for x in 0..<w where alpha[row + x] > options.alphaThreshold { any = true; break }
            if any { if yMin < 0 { yMin = y }; yMax = y }
        }
        var xMin = -1, xMax = -1
        for x in 0..<w {
            var any = false
            for y in 0..<h where alpha[y * w + x] > options.alphaThreshold { any = true; break }
            if any { if xMin < 0 { xMin = x }; xMax = x }
        }
        guard yMin >= 0, xMin >= 0 else { return nil }

        let wf = Float(w), hf = Float(h)
        let centerX: Float, centerY: Float, bboxSize: Float
        if options.keepOpticalAxis {
            centerX = wf / 2
            centerY = hf / 2
            let dx = max(abs(Float(xMax) - centerX), abs(Float(xMin) - centerX))
            let dy = max(abs(Float(yMax) - centerY), abs(Float(yMin) - centerY))
            bboxSize = max(dx, dy) * 2
        } else {
            centerX = (Float(xMin) + Float(xMax)) / 2
            centerY = (Float(yMin) + Float(yMax)) / 2
            bboxSize = max(Float(xMax - xMin), Float(yMax - yMin))
        }
        let cropSize = Int(bboxSize / options.fillRatio)
        let padSize = Float(cropSize) - bboxSize
        let padXFront = padSize * options.padXRatio
        let padYFront = padSize * options.padYRatio

        var cropX1 = Int(centerX - bboxSize / 2 - padXFront)
        var cropY1 = Int(centerY - bboxSize / 2 - padYFront)
        var cropX2 = cropX1 + cropSize
        var cropY2 = cropY1 + cropSize

        let padLeft = max(0, -cropX1)
        let padTop = max(0, -cropY1)
        let padRight = max(0, cropX2 - w)
        let padBottom = max(0, cropY2 - h)
        cropX1 = max(0, cropX1)
        cropY1 = max(0, cropY1)
        cropX2 = min(w, cropX2)
        cropY2 = min(h, cropY2)
        return CropInfo(cropX1: cropX1, cropY1: cropY1, cropX2: cropX2, cropY2: cropY2,
                        padLeft: padLeft, padRight: padRight, padTop: padTop, padBottom: padBottom)
    }

    // MARK: Area resize (INTER_AREA-style)

    /// Resampling table for one axis: for each destination index, source indices and weights (weights sum to 1).
    static func axisTable(src: Int, dst: Int) -> (indices: [[Int32]], weights: [[Float]]) {
        var indices = [[Int32]]()
        var weights = [[Float]]()
        indices.reserveCapacity(dst)
        weights.reserveCapacity(dst)
        if src >= dst {
            // downscale: exact area coverage (weights sum to 1)
            let scale = Float(src) / Float(dst)
            for d in 0..<dst {
                let start = Float(d) * scale
                let end = Float(d + 1) * scale
                let span = end - start
                let i0 = Int(floor(start))
                let i1 = min(src - 1, Int(ceil(end)) - 1)
                var idx = [Int32]()
                var wts = [Float]()
                var sum: Float = 0
                for i in i0...i1 {
                    let overlap = min(Float(i + 1), end) - max(Float(i), start)
                    if overlap > 0 {
                        idx.append(Int32(i))
                        wts.append(overlap / span)
                        sum += overlap / span
                    }
                }
                // normalize to guard against tiny float drift
                if sum != 0 { wts = wts.map { $0 / sum } }
                indices.append(idx)
                weights.append(wts)
            }
        } else {
            // upscale: nearest-like sampling (cv2 INTER_AREA behaves similarly to INTER_NEAREST when zooming in)
            let scale = Float(src) / Float(dst)
            for d in 0..<dst {
                let s = min(src - 1, max(0, Int(floor((Float(d) + 0.5) * scale))))
                indices.append([Int32(s)])
                weights.append([1.0])
            }
        }
        return (indices, weights)
    }

    /// Separable area resize on interleaved float data (channels interleaved).
    public static func areaResize(_ src: [Float], srcW: Int, srcH: Int, channels: Int,
                                  dstW: Int, dstH: Int) -> [Float] {
        let (hIdx, hWts) = axisTable(src: srcW, dst: dstW)
        let (vIdx, vWts) = axisTable(src: srcH, dst: dstH)
        // horizontal pass: (srcH, dstW, channels)
        var tmp = [Float](repeating: 0, count: srcH * dstW * channels)
        for y in 0..<srcH {
            let srcRow = y * srcW * channels
            let dstRow = y * dstW * channels
            for x in 0..<dstW {
                let idx = hIdx[x], wts = hWts[x]
                let outBase = dstRow + x * channels
                for k in 0..<idx.count {
                    let w = wts[k]
                    let inBase = srcRow + Int(idx[k]) * channels
                    for c in 0..<channels { tmp[outBase + c] += src[inBase + c] * w }
                }
            }
        }
        // vertical pass: (dstH, dstW, channels)
        var dst = [Float](repeating: 0, count: dstH * dstW * channels)
        for y in 0..<dstH {
            let idx = vIdx[y], wts = vWts[y]
            let outRow = y * dstW * channels
            for k in 0..<idx.count {
                let w = wts[k]
                let inRow = Int(idx[k]) * dstW * channels
                for x in 0..<(dstW * channels) { dst[outRow + x] += tmp[inRow + x] * w }
            }
        }
        return dst
    }

    // MARK: Edge color decontamination (for soft Vision masks)

    /// For pixels on a soft mask edge, the observed RGB is a mix of object and background color.
    /// Propagate colors outward from confident interior pixels (alpha >= 0.98) and replace the
    /// edge colors with the propagated foreground estimate, weighted by how transparent the pixel is.
    static func decontaminateEdgeColors(rgba: inout [UInt8], alpha: [Float], width w: Int, height h: Int) {
        let n = w * h
        var r = [Float](repeating: 0, count: n)
        var g = [Float](repeating: 0, count: n)
        var b = [Float](repeating: 0, count: n)
        var known = [Bool](repeating: false, count: n)
        for i in 0..<n where alpha[i] >= 0.98 {
            known[i] = true
            r[i] = Float(rgba[i * 4]) / 255.0
            g[i] = Float(rgba[i * 4 + 1]) / 255.0
            b[i] = Float(rgba[i * 4 + 2]) / 255.0
        }
        // Iterative 3x3 propagation into unknown edge pixels (alpha > 0)
        for _ in 0..<32 {
            var newR = r, newG = g, newB = b
            var newKnown = known
            var progressed = false
            for y in 0..<h {
                for x in 0..<w {
                    let i = y * w + x
                    if known[i] || alpha[i] <= 0.001 { continue }
                    var sr: Float = 0, sg: Float = 0, sb: Float = 0, cnt: Float = 0
                    let y0 = max(0, y - 1), y1 = min(h - 1, y + 1)
                    let x0 = max(0, x - 1), x1 = min(w - 1, x + 1)
                    for ny in y0...y1 {
                        for nx in x0...x1 {
                            let j = ny * w + nx
                            if known[j] { sr += r[j]; sg += g[j]; sb += b[j]; cnt += 1 }
                        }
                    }
                    if cnt > 0 {
                        newR[i] = sr / cnt; newG[i] = sg / cnt; newB[i] = sb / cnt
                        newKnown[i] = true
                        progressed = true
                    }
                }
            }
            r = newR; g = newG; b = newB; known = newKnown
            if !progressed { break }
        }
        // Replace edge colors: weight of the estimated foreground grows as alpha drops below ~0.95
        for i in 0..<n where alpha[i] > 0.001 && alpha[i] < 0.98 && known[i] {
            let a = alpha[i]
            let wEst: Float = 1.0 - smoothstep(0.55, 0.98, a)
            let obsR = Float(rgba[i * 4]) / 255.0
            let obsG = Float(rgba[i * 4 + 1]) / 255.0
            let obsB = Float(rgba[i * 4 + 2]) / 255.0
            rgba[i * 4] = UInt8(max(0, min(255, ((r[i] * wEst + obsR * (1 - wEst)) * 255).rounded())))
            rgba[i * 4 + 1] = UInt8(max(0, min(255, ((g[i] * wEst + obsG * (1 - wEst)) * 255).rounded())))
            rgba[i * 4 + 2] = UInt8(max(0, min(255, ((b[i] * wEst + obsB * (1 - wEst)) * 255).rounded())))
        }
    }

    @inline(__always)
    private static func smoothstep(_ e0: Float, _ e1: Float, _ x: Float) -> Float {
        let t = max(0, min(1, (x - e0) / (e1 - e0)))
        return t * t * (3 - 2 * t)
    }

    // MARK: Full preprocessing

    /// - Parameters:
    ///   - rgba: straight-alpha RGBA uint8 pixels (row-major, top-left origin)
    ///   - width, height: image dimensions
    ///   - options: preprocessing options
    ///   - externalAlpha: optional alpha mask in [0,1] (e.g. from Vision) used when the image has no alpha
    /// - Returns: straight RGBA float32 (518, 518, 4) in [0, 1]
    public static func preprocess(rgba: [UInt8], width w: Int, height h: Int,
                                  options: PreprocessOptions,
                                  externalAlpha: [Float]? = nil) -> MLXArray {
        precondition(rgba.count == w * h * 4)
        let r = options.imgResolution

        // Determine the working alpha
        var hasTransparency = false
        for i in 0..<(w * h) where rgba[i * 4 + 3] != 255 { hasTransparency = true; break }
        var alpha = [Float](repeating: 1, count: w * h)
        if hasTransparency {
            for i in 0..<(w * h) { alpha[i] = Float(rgba[i * 4 + 3]) / 255.0 }
        } else if let ext = externalAlpha {
            precondition(ext.count == w * h)
            alpha = ext
        } else {
            // no alpha channel: full opacity
            for i in 0..<(w * h) { alpha[i] = 1.0 }
        }

        // Working RGBA buffer (uint8, straight)
        var workRGBA = rgba
        if !hasTransparency, externalAlpha != nil {
            // Apply the external mask as alpha; keep original RGB as straight color (observed colors)
            for i in 0..<(w * h) {
                workRGBA[i * 4 + 3] = UInt8(max(0, min(255, (alpha[i] * 255).rounded())))
            }
            if options.decontaminate {
                decontaminateEdgeColors(rgba: &workRGBA, alpha: alpha, width: w, height: h)
            }
        }

        var outW = w, outH = h
        var out = workRGBA
        if options.crop, let info = determineCropAndPad(alpha: alpha, width: w, height: h, options: options) {
            let cw = info.cropX2 - info.cropX1
            let ch = info.cropY2 - info.cropY1
            outW = cw + info.padLeft + info.padRight
            outH = ch + info.padTop + info.padBottom
            out = [UInt8](repeating: 0, count: outW * outH * 4)
            for y in 0..<ch {
                let srcRow = (info.cropY1 + y) * w * 4 + info.cropX1 * 4
                let dstRow = ((y + info.padTop) * outW + info.padLeft) * 4
                for i in 0..<(cw * 4) { out[dstRow + i] = workRGBA[srcRow + i] }
            }
        } else if options.removeBackground {
            // pad to square, centered, zero alpha
            let maxDim = max(w, h)
            let padH = maxDim - h, padW = maxDim - w
            let padTop = padH / 2, padLeft = padW / 2
            outW = maxDim; outH = maxDim
            out = [UInt8](repeating: 0, count: maxDim * maxDim * 4)
            for y in 0..<h {
                let srcRow = y * w * 4
                let dstRow = ((y + padTop) * maxDim + padLeft) * 4
                for i in 0..<(w * 4) { out[dstRow + i] = workRGBA[srcRow + i] }
            }
        } else {
            // center crop to square
            let minDim = min(w, h)
            let sy = (h - minDim) / 2, sx = (w - minDim) / 2
            outW = minDim; outH = minDim
            out = [UInt8](repeating: 0, count: minDim * minDim * 4)
            for y in 0..<minDim {
                let srcRow = (sy + y) * w * 4 + sx * 4
                let dstRow = y * minDim * 4
                for i in 0..<(minDim * 4) { out[dstRow + i] = workRGBA[srcRow + i] }
            }
        }

        // _resize_square: alpha-weighted INTER_AREA on premultiplied rgb + alpha, then unpremultiply
        let n = outW * outH
        var premult = [Float](repeating: 0, count: n * 3)
        var aArr = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let a = Float(out[i * 4 + 3]) / 255.0
            aArr[i] = a
            premult[i * 3 + 0] = Float(out[i * 4 + 0]) / 255.0 * a
            premult[i * 3 + 1] = Float(out[i * 4 + 1]) / 255.0 * a
            premult[i * 3 + 2] = Float(out[i * 4 + 2]) / 255.0 * a
        }
        let pDs = areaResize(premult, srcW: outW, srcH: outH, channels: 3, dstW: r, dstH: r)
        let aDs = areaResize(aArr, srcW: outW, srcH: outH, channels: 1, dstW: r, dstH: r)

        var rgbaOut = [Float](repeating: 0, count: r * r * 4)
        let minAlpha: Float = 1.0 / 255.0
        for i in 0..<(r * r) {
            let a = max(0, min(1, aDs[i]))
            for c in 0..<3 {
                var v: Float = 0
                if a >= minAlpha { v = pDs[i * 3 + c] / a }
                rgbaOut[i * 4 + c] = max(0, min(1, v))
            }
            rgbaOut[i * 4 + 3] = a
        }
        return MLXArray(rgbaOut).reshaped(r, r, 4)
    }
}

/// Vision foreground subject mask (macOS 14+): `GenerateForegroundInstanceMaskRequest`.
public enum SubjectMask {
    public enum MaskError: Error { case unsupportedPixelFormat(UInt32), noSubject }

    /// Returns a float alpha mask in [0, 1] at the image's pixel dimensions (row-major, top-left origin).
    public static func alphaMask(cgImage: CGImage) async throws -> (mask: [Float], width: Int, height: Int) {
        let request = GenerateForegroundInstanceMaskRequest()
        let handler = ImageRequestHandler(cgImage)
        guard let observation = try await handler.perform(request) else { throw MaskError.noSubject }
        let instances = observation.allInstances
        guard !instances.isEmpty else { throw MaskError.noSubject }
        let pb = try observation.generateScaledMask(for: instances, scaledToImageFrom: handler)
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let fmt = CVPixelBufferGetPixelFormatType(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else { throw MaskError.noSubject }
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        var mask = [Float](repeating: 0, count: w * h)
        switch fmt {
        case kCVPixelFormatType_OneComponent32Float:
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float32.self)
                for x in 0..<w { mask[y * w + x] = row[x] }
            }
        case kCVPixelFormatType_OneComponent8:
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: UInt8.self)
                for x in 0..<w { mask[y * w + x] = Float(row[x]) / 255.0 }
            }
        case kCVPixelFormatType_OneComponent16Half:
            for y in 0..<h {
                let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float16.self)
                for x in 0..<w { mask[y * w + x] = Float(row[x]) }
            }
        default:
            throw MaskError.unsupportedPixelFormat(fmt)
        }
        return (mask: mask, width: w, height: h)
    }
}
