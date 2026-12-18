import Foundation
import MLX

/// Final 3D Gaussian parameters, flattened to (n, ...) rows.
public struct GaussianCloud: @unchecked Sendable {
    public var xyz: MLXArray        // (n, 3)
    public var quaternion: MLXArray // (n, 4) unit quaternion xyzw
    public var scaling: MLXArray    // (n, 3) activated std
    public var opacity: MLXArray    // (n, 1) [0, 1]
    public var rgbSH: MLXArray      // (n, 16, 3) raw SH coefficients (degree 3)

    public var count: Int { xyz.shape[0] }
}

/// Port of the post-processing in `inference_estimate_gaussians_mlx` + `GaussianDecoderXv.decode_gs`
/// + `plibs.gs_utils.Gaussians` (activation / normalization of the raw decoder outputs).
public enum GaussianPostprocess {
    public static func decode(shapeOut: MLXArray, colorOut: MLXArray, initCoord: MLXArray,
                              config: GaussianDecoderConfig) -> GaussianCloud {
        let bm = shapeOut.shape[0]
        let k = config.gsExpansionRatio
        let shape = shapeOut.reshaped(bm, k, 10)
        let color = colorOut.reshaped(bm, k, 49)

        let xyzRaw = shape[0..., 0..., 0..<3]
        let quatPre = shape[0..., 0..., 3..<7]
        let scalingLogit = shape[0..., 0..., 7..<10]
        let opacityLogit = color[0..., 0..., 0..<1]
        let rgbSH = color[0..., 0..., 1..<49].reshaped(bm, k, 16, 3)

        // quaternion: L2 normalize with torch's eps=1e-12 clamp
        let qNorm = sqrt((quatPre * quatPre).sum(axis: -1, keepDims: true))
        let quaternion = quatPre / maximum(qNorm, MLXArray(Float(1e-12)))

        // scaling: sigmoid(logit + bias) * scalar, then sqrt(s^2 + min_scaling^2)
        var scaling = sigmoid(scalingLogit + config.scalingLogitBias) * config.scalingScalar
        if config.minScaling > 1e-8 {
            scaling = sqrt(scaling * scaling + config.minScaling * config.minScaling)
        }

        // opacity: sigmoid(scale * logit + bias), mapped to [min_opacity, max_opacity]
        var opacity = sigmoid(config.opacityLogitScale * opacityLogit + config.opacityLogitBias)
        opacity = opacity * (config.maxOpacity - config.minOpacity) + config.minOpacity

        // xyz: (sigmoid(raw) * 2 - 1) * region_scaling + init_coord
        let xyzLocal = (sigmoid(xyzRaw) * 2 - 1) * config.regionScaling
        let xyz = xyzLocal + initCoord.expandedDimensions(axis: 1)

        let n = bm * k
        return GaussianCloud(
            xyz: xyz.reshaped(n, 3),
            quaternion: quaternion.reshaped(n, 4),
            scaling: scaling.reshaped(n, 3),
            opacity: opacity.reshaped(n, 1),
            rgbSH: rgbSH.reshaped(n, 16, 3))
    }
}

/// Writes the standard 3DGS binary little-endian PLY layout (matching plibs.gs_utils.Gaussians.save_ply):
/// x,y,z, nx,ny,nz(=0), f_dc_0..2, f_rest_0..44 (channel-major), opacity(logit), scale_0..2(log), rot_0..3.
public enum PLYWriter {
    public static let shDegree = 3
    public static let numRest = ((shDegree + 1) * (shDegree + 1) - 1) * 3  // 45

    public static func header(vertexCount n: Int) -> String {
        var lines = ["ply", "format binary_little_endian 1.0", "element vertex \(n)"]
        lines += ["x", "y", "z", "nx", "ny", "nz"].map { "property float \($0)" }
        lines += (0..<3).map { "property float f_dc_\($0)" }
        lines += (0..<numRest).map { "property float f_rest_\($0)" }
        lines.append("property float opacity")
        lines += (0..<3).map { "property float scale_\($0)" }
        lines += (0..<4).map { "property float rot_\($0)" }
        lines.append("end_header")
        return lines.joined(separator: "\n") + "\n"
    }

    /// Returns the packed (n, 62) float32 matrix of PLY vertex records.
    public static func vertexMatrix(_ g: GaussianCloud) -> MLXArray {
        let n = g.count
        let zeros3 = zeros([n, 3])
        let dc = g.rgbSH[0..., 0, 0...]  // (n, 3)
        // channel-major rest: (n, 15, 3) -> (n, 3, 15) -> (n, 45)
        let rest = g.rgbSH[0..., 1..., 0...].transposed(0, 2, 1).reshaped(n, numRest)
        let opacityLogit = log(g.opacity) - log(1 - g.opacity)
        let scaleLog = log(g.scaling)
        let cols = [g.xyz, zeros3, dc, rest, opacityLogit, scaleLog, g.quaternion]
        return concatenated(cols, axis: 1)  // (n, 62)
    }

    public static func write(_ g: GaussianCloud, to url: URL) throws {
        let matrix = vertexMatrix(g)
        eval(matrix)
        let values: [Float] = matrix.asArray(Float.self)
        var data = Data(header(vertexCount: g.count).utf8)
        values.withUnsafeBufferPointer { buf in
            data.append(UnsafeBufferPointer(start: UnsafeRawPointer(buf.baseAddress!).assumingMemoryBound(to: UInt8.self),
                                            count: buf.count * MemoryLayout<Float>.size))
        }
        try data.write(to: url, options: .atomic)
    }
}
