import Foundation
import MLX
import MLXNN

// Port of `MeshDecoder_v2` with `sparse_impl="lito"` (Apple's `point_decoder.py` + `sparse_mesh_head.py`):
// tokens -> perceiver -> sparse 4x upsample (2 subdivide blocks) -> 101 FlexiCubes features per 256^3 voxel.

public struct MeshDecoderConfig: Codable, Sendable {
    public var dimLatent: Int = 32
    public var gridSize: Int = 64
    public var perceiverDim: Int = 512
    public var perceiverNumBlocks: Int = 6
    public var perceiverNumSelfAttn: Int = 2
    public var perceiverSelfAttnType: String = "localized_voxel"
    public var numHeads: Int = 16
    public var mlpRatio: Float = 4
    public var linearInAttnAddBias: Bool = true
    public var mlpAddBias: Bool = true
    public var modelVertexNormal: Bool = true
    public var numGivenMlpLayers: Int = 1
    public var dimPos: Int = 3
    public var includeInput: Bool = true
    public var minFreqLog2: Float = 0
    public var maxFreqLog2: Float = 12
    public var numFreqs: Int = 32
    public var logSampling: Bool = true
    public var gridMinXyzW: Float = -1
    public var gridMaxXyzW: Float = 1

    public init() {}

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        dimLatent = try c.decodeIfPresent(Int.self, forKey: .dimLatent) ?? 32
        gridSize = try c.decodeIfPresent(Int.self, forKey: .gridSize) ?? 64
        perceiverDim = try c.decodeIfPresent(Int.self, forKey: .perceiverDim) ?? 512
        perceiverNumBlocks = try c.decodeIfPresent(Int.self, forKey: .perceiverNumBlocks) ?? 6
        perceiverNumSelfAttn = try c.decodeIfPresent(Int.self, forKey: .perceiverNumSelfAttn) ?? 2
        perceiverSelfAttnType = try c.decodeIfPresent(String.self, forKey: .perceiverSelfAttnType) ?? "localized_voxel"
        numHeads = try c.decodeIfPresent(Int.self, forKey: .numHeads) ?? 16
        mlpRatio = try c.decodeIfPresent(Float.self, forKey: .mlpRatio) ?? 4
        linearInAttnAddBias = try c.decodeIfPresent(Bool.self, forKey: .linearInAttnAddBias) ?? true
        mlpAddBias = try c.decodeIfPresent(Bool.self, forKey: .mlpAddBias) ?? true
        modelVertexNormal = try c.decodeIfPresent(Bool.self, forKey: .modelVertexNormal) ?? true
        numGivenMlpLayers = try c.decodeIfPresent(Int.self, forKey: .numGivenMlpLayers) ?? 1
        dimPos = try c.decodeIfPresent(Int.self, forKey: .dimPos) ?? 3
        includeInput = try c.decodeIfPresent(Bool.self, forKey: .includeInput) ?? true
        minFreqLog2 = try c.decodeIfPresent(Float.self, forKey: .minFreqLog2) ?? 0
        maxFreqLog2 = try c.decodeIfPresent(Float.self, forKey: .maxFreqLog2) ?? 12
        numFreqs = try c.decodeIfPresent(Int.self, forKey: .numFreqs) ?? 32
        logSampling = try c.decodeIfPresent(Bool.self, forKey: .logSampling) ?? true
        gridMinXyzW = try c.decodeIfPresent(Float.self, forKey: .gridMinXyzW) ?? -1
        gridMaxXyzW = try c.decodeIfPresent(Float.self, forKey: .gridMaxXyzW) ?? 1
    }
}

// MARK: - Sparse helpers

/// GroupNorm(32, C, eps=1e-5) over all voxels of one object (PyTorch `F.group_norm` on (1, C, N)).
final class MeshGroupNorm: Module {
    let groups: Int
    let dims: Int
    let eps: Float
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "bias") var bias: MLXArray

    init(groups: Int = 32, dims: Int, eps: Float = 1e-5) {
        self.groups = groups
        self.dims = dims
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([dims])
        self._bias.wrappedValue = MLXArray.zeros([dims])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let n = x.shape[0], c = x.shape[1]
        let g = groups, cg = c / g
        let xf = x.asType(.float32)
        // (N, C) -> (G, C/G * N): each group normalizes over its channels and all voxels.
        let xr = xf.transposed(1, 0).reshaped(g, cg * n)
        let mean = MLX.mean(xr, axis: 1, keepDims: true)
        let centered = xr - mean
        let variance = MLX.mean(centered * centered, axis: 1, keepDims: true)
        let normed = centered * rsqrt(variance + eps)
        let out = normed.reshaped(g, cg, n).transposed(2, 0, 1).reshaped(n, c)
        let w = weight.asType(.float32).reshaped(1, g, cg)
        let b = bias.asType(.float32).reshaped(1, g, cg)
        return (out.reshaped(n, g, cg) * w + b).reshaped(n, c).asType(x.dtype)
    }
}

final class MeshConvParams: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "bias") var bias: MLXArray

    init(outChannels: Int, kernel: Int, inChannels: Int) {
        self._weight.wrappedValue = MLXArray.zeros([outChannels, kernel, kernel, kernel, inChannels])
        self._bias.wrappedValue = MLXArray.zeros([outChannels])
    }
}

/// Neighbour indices for 3x3x3 submanifold convs on one voxel set: `count * 27` row indices
/// (kernel order kx, ky, kz with kz fastest), pointing at the sentinel zero row (`count`) when absent.
struct SparseNeighborMap {
    let count: Int
    let indices: [Int32]

    static func build(coords: [Int32], count: Int, resolution: Int) -> SparseNeighborMap {
        let res = resolution
        let res2 = res * res
        var table = [Int32](repeating: -1, count: res * res * res)
        coords.withUnsafeBufferPointer { c in
            table.withUnsafeMutableBufferPointer { t in
                for i in 0..<count {
                    let x = Int(c[i * 3]), y = Int(c[i * 3 + 1]), z = Int(c[i * 3 + 2])
                    t[(x * res + y) * res + z] = Int32(i)
                }
            }
        }
        let sentinel = Int32(count)
        var indices = [Int32](repeating: sentinel, count: count * 27)
        coords.withUnsafeBufferPointer { c in
            indices.withUnsafeMutableBufferPointer { out in
                table.withUnsafeBufferPointer { t in
                    var o = 0
                    for i in 0..<count {
                        let x = Int(c[i * 3]), y = Int(c[i * 3 + 1]), z = Int(c[i * 3 + 2])
                        for dx in -1...1 {
                            let nx = x + dx
                            let xOk = nx >= 0 && nx < res
                            for dy in -1...1 {
                                let ny = y + dy
                                let xyOk = xOk && ny >= 0 && ny < res
                                for dz in -1...1 {
                                    let nz = z + dz
                                    if xyOk && nz >= 0 && nz < res {
                                        let v = t[(nx * res + ny) * res + nz]
                                        out[o] = v >= 0 ? v : sentinel
                                    } else {
                                        out[o] = sentinel
                                    }
                                    o += 1
                                }
                            }
                        }
                    }
                }
            }
        }
        return SparseNeighborMap(count: count, indices: indices)
    }
}

final class MeshSubMConv3d: Module {
    let inChannels: Int
    let outChannels: Int
    let kernelSize: Int
    @ModuleInfo(key: "conv") var conv: MeshConvParams

    init(inChannels: Int, outChannels: Int, kernelSize: Int) {
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.kernelSize = kernelSize
        self._conv.wrappedValue = MeshConvParams(outChannels: outChannels, kernel: kernelSize, inChannels: inChannels)
    }

    func callAsFunction(_ feats: MLXArray, neighborMap: SparseNeighborMap) -> MLXArray {
        let n = feats.shape[0]
        let ci = feats.shape[1]
        let co = conv.weight.shape[0]
        let bias = conv.bias
        if kernelSize == 1 {
            // spconv's 1x1 path: `features @ weight.reshape(ci, co) + bias` — a plain reshape of the
            // (co, 1, 1, 1, ci) memory, NOT a transpose (the decoder was trained with it).
            let w = conv.weight.reshaped(ci, co)
            return matmul(feats, w) + bias
        }
        // weight (co, 3, 3, 3, ci) -> (27 * ci, co) with kernel order (kx, ky, kz)
        let w = conv.weight.reshaped(co, 27, ci).transposed(1, 2, 0).reshaped(27 * ci, co)
        let featsZero = concatenated([feats, MLXArray.zeros([1, ci], dtype: feats.dtype)], axis: 0)
        // Chunk voxels so the gathered (chunk, 27, ci) stays around 64 MB.
        let chunk = max(256, min(8192, 16_000_000 / (27 * ci)))
        var outs: [MLXArray] = []
        var start = 0
        while start < n {
            let len = min(chunk, n - start)
            let lo = start * 27, hi = (start + len) * 27
            let idx = MLXArray(Array(neighborMap.indices[lo..<hi])).reshaped(len, 27)
            let gathered = take(featsZero, idx, axis: 0)  // (len, 27, ci)
            let out = matmul(gathered.reshaped(len, 27 * ci), w) + bias
            outs.append(out)
            start += len
        }
        return outs.count == 1 ? outs[0] : concatenated(outs, axis: 0)
    }
}

/// TRELLIS `SparseSubdivideBlock3d` with `sparse_impl="lito"` parameter names.
final class MeshSubdivideBlock3d: Module {
    let channels: Int
    let outChannels: Int
    let resolution: Int

    @ModuleInfo(key: "act_norm") var actNorm: MeshGroupNorm
    @ModuleInfo(key: "out_conv0") var outConv0: MeshSubMConv3d
    @ModuleInfo(key: "out_norm") var outNorm: MeshGroupNorm
    @ModuleInfo(key: "out_conv1") var outConv1: MeshSubMConv3d
    @ModuleInfo(key: "skip_conv") var skipConv: MeshSubMConv3d

    init(channels: Int, outChannels: Int, resolution: Int) {
        self.channels = channels
        self.outChannels = outChannels
        self.resolution = resolution
        self._actNorm.wrappedValue = MeshGroupNorm(groups: 32, dims: channels)
        self._outConv0.wrappedValue = MeshSubMConv3d(inChannels: channels, outChannels: outChannels, kernelSize: 3)
        self._outNorm.wrappedValue = MeshGroupNorm(groups: 32, dims: outChannels)
        self._outConv1.wrappedValue = MeshSubMConv3d(inChannels: outChannels, outChannels: outChannels, kernelSize: 3)
        self._skipConv.wrappedValue = MeshSubMConv3d(inChannels: channels, outChannels: outChannels, kernelSize: 1)
    }

    private func subdivideFeatures(_ x: MLXArray) -> MLXArray {
        let n = x.shape[0], c = x.shape[1]
        return broadcast(x.expandedDimensions(axis: 1), to: [n, 8, c]).reshaped(n * 8, c)
    }

    func callAsFunction(_ x: MLXArray, neighborMap: SparseNeighborMap) -> MLXArray {
        var h = silu(actNorm(x))
        h = subdivideFeatures(h)
        let xSub = subdivideFeatures(x)
        h = outConv0(h, neighborMap: neighborMap)
        h = silu(outNorm(h))
        h = outConv1(h, neighborMap: neighborMap)
        return h + skipConv(xSub, neighborMap: neighborMap)
    }
}

// MARK: - MeshDecoder_v2

/// Subdivide (n, 3) integer voxel coords into (8n, 3) children (x slowest, z fastest), matching
/// `nonzero(ones(2, 2, 2))` + `coords * 2 + offset`.
func subdivideCoords(_ coords: [Int32], count: Int) -> [Int32] {
    var out = [Int32](repeating: 0, count: count * 8 * 3)
    let offsets: [Int32] = [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1]
    coords.withUnsafeBufferPointer { c in
        out.withUnsafeMutableBufferPointer { o in
            for i in 0..<count {
                let x = c[i * 3] * 2, y = c[i * 3 + 1] * 2, z = c[i * 3 + 2] * 2
                for k in 0..<8 {
                    let base = (i * 8 + k) * 3
                    o[base] = x + offsets[k * 3]
                    o[base + 1] = y + offsets[k * 3 + 1]
                    o[base + 2] = z + offsets[k * 3 + 2]
                }
            }
        }
    }
    return out
}

public struct MeshDecodeTimings: Sendable {
    public var network: Double = 0
    public var extract: Double = 0
    public var color: Double = 0
    public var glb: Double = 0
    public init() {}
}

final class MeshDecoderV2: Module {
    let config: MeshDecoderConfig
    let outChannels = 101

    @ModuleInfo(key: "xyz_encoding") var xyzEncoding: FourierEmbed
    @ModuleInfo(key: "point_linear") var pointLinear: Linear
    @ModuleInfo(key: "point_mlp") var pointMlp: MLXOutputMLP?
    @ModuleInfo(key: "perceiver") var perceiver: MLXSPointPerceiverEncoder
    @ModuleInfo(key: "upsample") var upsample: [MeshSubdivideBlock3d]
    @ModuleInfo(key: "out_layer") var outLayer: Linear

    init(_ config: MeshDecoderConfig) {
        self.config = config
        let xyzEnc = FourierEmbed(
            dimPos: config.dimPos, includeInput: config.includeInput,
            minFreqLog2: config.minFreqLog2, maxFreqLog2: config.maxFreqLog2,
            numFreqs: config.numFreqs, logSampling: config.logSampling)
        self._xyzEncoding.wrappedValue = xyzEnc
        let d = config.perceiverDim
        self._pointLinear.wrappedValue = Linear(xyzEnc.dimOut, d)
        if config.numGivenMlpLayers > 0 {
            self._pointMlp.wrappedValue = MLXOutputMLP(
                numLayers: config.numGivenMlpLayers, dimIn: d, dimHidden: d, dimOut: d,
                mlpType: "swiglu", mlpAddBias: config.mlpAddBias, contract: false)
        } else {
            self._pointMlp.wrappedValue = nil
        }
        let blocks = (0..<config.perceiverNumBlocks).map { _ in
            MLXSPointPerceiverEncoderBlock(
                dimLatent: d, dimToken: config.dimLatent, dimQKV: d,
                crossAttnType: "global", selfAttnType: config.perceiverSelfAttnType,
                numSelfAttn: config.perceiverNumSelfAttn, numSelfHeads: config.numHeads,
                numCrossHeads: config.numHeads, useRmsNorm: true, mlpRatio: config.mlpRatio,
                mlpType: "swiglu", linearInAttnAddBias: config.linearInAttnAddBias,
                mlpAddBias: config.mlpAddBias, addKvLinear: true)
        }
        self._perceiver.wrappedValue = MLXSPointPerceiverEncoder(blocks: blocks)
        self._upsample.wrappedValue = [
            MeshSubdivideBlock3d(channels: d, outChannels: d / 4, resolution: config.gridSize),
            MeshSubdivideBlock3d(channels: d / 4, outChannels: d / 8, resolution: config.gridSize * 2),
        ]
        self._outLayer.wrappedValue = Linear(d / 8, outChannels, bias: true)
        super.init()
    }

    /// Runs perceiver + sparse upsample + output layer for one object.
    /// - Parameters:
    ///   - latent: (1, numLatent, dimLatent) unnormalized tokens.
    ///   - cells: occupied 64^3 cells (i, j, k), lexicographic (x slowest), length 3 * n.
    /// - Returns: features (64 n, 101) at 256^3 voxel coordinates and those coordinates (64 n, 3).
    func forwardFeatures(latent: MLXArray, cells: [Int32], timing: inout MeshDecodeTimings)
        -> (features: MLXArray, voxelCoords: [Int32]) {
        let t0 = Date()
        let n = cells.count / 3
        let cfg = config
        let gridSize = cfg.gridSize
        let cw = (cfg.gridMaxXyzW - cfg.gridMinXyzW) / Float(gridSize)
        var occXYZ = [Float](repeating: 0, count: n * 3)
        for i in 0..<(n * 3) {
            occXYZ[i] = (Float(cells[i]) + 0.5) * cw + cfg.gridMinXyzW
        }
        let occCoord = MLXArray(occXYZ).reshaped(n, 3)

        // query init: Fourier embed -> point_linear -> point_mlp
        var query = pointLinear(xyzEncoding(occCoord))
        if let pm = pointMlp { query = pm(query) }

        // perceiver (q: occupied cells, kv: latent tokens)
        let selfCellWidths = [Float](repeating: (2.0 / Float(gridSize)) * 8.0, count: cfg.perceiverNumBlocks)
        let voxelInfos = Voxelization.infosPerBlock(
            initCoord: occCoord, selfCellWidths: selfCellWidths, numSelfAttn: cfg.perceiverNumSelfAttn)
        let infosOptional: [[VoxelInfo]?] = voxelInfos.map { $0 as [VoxelInfo]? }
        let latentPacked = latent.reshaped(latent.dim(1), latent.dim(2))
        let queryLatent = perceiver(
            inputTokens: latentPacked, latentTokens: query,
            qSeqLens: [n], kvSeqLens: [latentPacked.dim(0)],
            voxelInfosPerBlock: infosOptional)
        eval(queryLatent)

        // sparse 4x upsample: 64^3 -> 128^3 -> 256^3
        let coords1 = subdivideCoords(cells, count: n)
        let map1 = SparseNeighborMap.build(coords: coords1, count: n * 8, resolution: gridSize * 2)
        var h = upsample[0](queryLatent, neighborMap: map1)
        eval(h)

        let coords2 = subdivideCoords(coords1, count: n * 8)
        let map2 = SparseNeighborMap.build(coords: coords2, count: n * 64, resolution: gridSize * 4)
        h = upsample[1](h, neighborMap: map2)
        eval(h)

        let out = outLayer(h)
        eval(out)
        timing.network = Date().timeIntervalSince(t0)
        return (out, coords2)
    }
}
