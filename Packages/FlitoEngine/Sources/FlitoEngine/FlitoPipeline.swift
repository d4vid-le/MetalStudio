import Foundation
import MLX

/// Timing breakdown of one generation, in seconds.
public struct GenerationTimings: Sendable, Codable {
    public var conditioning: Double = 0
    public var sampling: Double = 0
    public var voxelDecode: Double = 0
    public var gaussianDecode: Double = 0
    public var postprocess: Double = 0
    public var total: Double { conditioning + sampling + voxelDecode + gaussianDecode + postprocess }
}

public struct GenerationResult {
    public var cloud: GaussianCloud
    public var timings: GenerationTimings
    public var occupiedCells: Int
    public var latent: MLXArray  // (1, numLatent, dimLatent) unnormalized
}

public enum FlitoError: Error, CustomStringConvertible {
    case unsupportedEngine(String)
    case badInputShape([Int])
    public var description: String {
        switch self {
        case .unsupportedEngine(let e): return "unsupported sampler engine '\(e)' (IMF ported so far)"
        case .badInputShape(let s): return "expected RGBA input of shape (518, 518, 4), got \(s)"
        }
    }
}

/// End-to-end native FLiTo image-to-3D pipeline (pure Swift + MLX Swift).
public final class FlitoPipeline {
    public let manifest: FlitoManifest
    public let weightsDir: URL

    let spatialDino: MLXSpatialDinov2
    let velocityModel: MultiHeadFullSelfDiffusionTransformer
    let gaussianDecoder: MLXGaussianDecoderXv
    let voxelDecoder: SSLatentDecoder
    let sparseStructureDecoder: SparseStructureDecoder

    /// Loads a converted weights directory (manifest.json + *.safetensors).
    public init(weightsDir: URL) throws {
        self.weightsDir = weightsDir
        let manifest = try FlitoManifest.load(from: weightsDir.appendingPathComponent("manifest.json"))
        self.manifest = manifest
        guard manifest.recipe.engine == "imf" else {
            throw FlitoError.unsupportedEngine(manifest.recipe.engine)
        }

        // Spatial DINO (fp32)
        self.spatialDino = MLXSpatialDinov2(manifest.spatialDino.arch)
        try WeightLoader.load(spatialDino, from: weightsDir.appendingPathComponent("spatial_dino.safetensors"))

        // Velocity estimator (DiT-IMF), fp16 compute like Apple's MLX path
        let arch = manifest.velocityEstimator.arch
        var cfg = DiTIMFConfig()
        cfg.numLatent = arch.numLatent
        cfg.dimLatent = arch.dimLatent
        cfg.dimHidden = arch.dimHidden
        cfg.dimCondToken = arch.dimCondToken
        cfg.patchSize = arch.patchSize
        cfg.numSelfHeads = arch.numSelfHeads
        cfg.useRmsnorm = arch.useRmsnorm ?? true
        cfg.useSwiglu = arch.useSwiglu ?? true
        cfg.mlpRatio = arch.mlpRatio ?? 4.0
        cfg.dimOutput = arch.dimOutput ?? arch.dimLatent
        cfg.numTimeStartTokens = arch.numTimeStartTokens ?? 0
        cfg.numTimeEndTokens = arch.numTimeEndTokens ?? 0
        cfg.numTimeDeltaTokens = arch.numTimeDeltaTokens ?? 0
        cfg.numCfgScaleTokens = arch.numCfgScaleTokens ?? 0
        cfg.numCfgStartTimeTokens = arch.numCfgStartTimeTokens ?? 0
        cfg.numCfgEndTimeTokens = arch.numCfgEndTimeTokens ?? 0
        cfg.numSharedBlocks = arch.numSharedBlocks ?? 30
        cfg.numModalityBlocks = arch.numModalityBlocks ?? 0
        cfg.numModalities = arch.numModalities ?? 1
        let vel = MultiHeadFullSelfDiffusionTransformer(cfg)
        try WeightLoader.load(vel, from: weightsDir.appendingPathComponent("velocity_estimator.safetensors"))
        WeightLoader.cast(vel, to: .float16)
        self.velocityModel = vel

        // Gaussian decoder (fp32)
        self.gaussianDecoder = MLXGaussianDecoderXv(manifest.gaussianDecoder.arch)
        try WeightLoader.load(gaussianDecoder, from: weightsDir.appendingPathComponent("gaussian_decoder.safetensors"))

        // Voxel decoder + TRELLIS sparse structure decoder (fp32)
        self.voxelDecoder = SSLatentDecoder(manifest.voxelDecoder.arch)
        try WeightLoader.load(voxelDecoder, from: weightsDir.appendingPathComponent("voxel_decoder.safetensors"))
        self.sparseStructureDecoder = SparseStructureDecoder()
        try WeightLoader.load(sparseStructureDecoder, from: weightsDir.appendingPathComponent("sparse_structure_decoder.safetensors"))
    }

    /// Runs image conditioning + sampling. Returns unnormalized latent (1, numLatent, dimLatent).
    public func sampleLatent(rgba: MLXArray, seed: UInt64, timings: inout GenerationTimings) -> MLXArray {
        let t0 = Date()
        let rgb = rgba[0..., 0..., 0..<3]
        let alpha = rgba[0..., 0..., 3..<4]
        let premult = rgb * alpha
        let rgbNCHW = premult.expandedDimensions(axis: 0).transposed(0, 3, 1, 2)  // (1,3,518,518)
        let alphaNCHW = alpha.expandedDimensions(axis: 0).transposed(0, 3, 1, 2)  // (1,1,518,518)
        var condTokens = spatialDino(premultipliedRGB: rgbNCHW, alpha: alphaNCHW)  // (1, 1374, 5120) fp32
        eval(condTokens)
        timings.conditioning = Date().timeIntervalSince(t0)

        // Sampling (IMF / MeanFlow Euler loop)
        let t1 = Date()
        let latentCfg = manifest.latent
        let steps = manifest.recipe.steps
        let cfgScale = manifest.recipe.cfgScale
        let b = 1
        MLX.seed(seed)
        var x = MLX.normal([b, latentCfg.numLatent, latentCfg.dimLatent])
        let cond16 = condTokens.asType(.float16)
        let tsArr: [Float] = linspace(latentCfg.tEps, Float(1.0), count: steps + 1).asArray(Float.self)
        let cfgScaleArr = full([b], values: MLXArray(cfgScale))
        let cfgStartArr = full([b], values: MLXArray(Float(0.0)))
        let cfgEndArr = full([b], values: MLXArray(Float(1.0)))

        for i in 0..<steps {
            let tStart = MLXArray(Array(repeating: tsArr[i], count: b)).asType(.float16)
            let tEnd = MLXArray(Array(repeating: tsArr[i + 1], count: b)).asType(.float16)
            let outs = velocityModel(
                tokens: x.asType(.float16), tStart: tStart, tEnd: tEnd,
                cfgScale: cfgScaleArr, cfgStartTime: cfgStartArr, cfgEndTime: cfgEndArr,
                cond: cond16, condDropMask: nil, modalityIdxs: [0])
            let u = outs[0].asType(.float32)
            let h = (tEnd - tStart).asType(.float32).reshaped(b, 1, 1)
            x = x + h * u
            eval(x)
        }
        // unnormalize: feature = normalized * std + mean
        let latent = x * latentCfg.latentStd + latentCfg.latentMean
        eval(latent)
        timings.sampling = Date().timeIntervalSince(t1)
        return latent
    }

    /// Decodes latent tokens into a Gaussian cloud.
    public func decodeGaussians(latent: MLXArray, timings: inout GenerationTimings) -> (GaussianCloud, Int) {
        let t2 = Date()
        let ss = voxelDecoder(latent)  // (1, 8, 16, 16, 16)
        let logits = sparseStructureDecoder(ss)  // (1, 1, 64, 64, 64)
        let grid = sigmoid(logits)
        eval(grid)
        timings.voxelDecode = Date().timeIntervalSince(t2)

        // Occupied cells -> init_coord: nonzero on (x, y, z) order, cell centers
        let t3 = Date()
        let g: [Float] = grid.asArray(Float.self)
        let res = 64
        let cw: Float = 2.0 / Float(res)
        var coords = [Float]()
        coords.reserveCapacity(8192 * 3)
        for x in 0..<res {
            for y in 0..<res {
                for z in 0..<res {
                    let idx = ((z * res) + y) * res + x
                    if g[idx] >= 0.5 {
                        coords.append((Float(x) + 0.5) * cw - 1)
                        coords.append((Float(y) + 0.5) * cw - 1)
                        coords.append((Float(z) + 0.5) * cw - 1)
                    }
                }
            }
        }
        let n = coords.count / 3
        let initCoord = MLXArray(coords).reshaped(n, 3)
        let gdCfg = manifest.gaussianDecoder.arch
        let voxelInfos = Voxelization.infosPerBlock(
            initCoord: initCoord, selfCellWidths: gdCfg.selfCellWidths, numSelfAttn: gdCfg.numSelfAttn)
        let latentPacked = latent.reshaped(manifest.latent.numLatent, manifest.latent.dimLatent)
        let (shapeOut, colorOut) = gaussianDecoder(
            latent: latentPacked, initQueryCoord: initCoord,
            qSeqLens: [n], kvSeqLens: [manifest.latent.numLatent], voxelInfosPerBlock: voxelInfos)
        eval(shapeOut, colorOut)
        timings.gaussianDecode = Date().timeIntervalSince(t3)

        let t4 = Date()
        let cloud = GaussianPostprocess.decode(shapeOut: shapeOut, colorOut: colorOut, initCoord: initCoord, config: gdCfg)
        eval(cloud.xyz, cloud.quaternion, cloud.scaling, cloud.opacity, cloud.rgbSH)
        timings.postprocess = Date().timeIntervalSince(t4)
        return (cloud, n)
    }

    /// Full generation from a preprocessed 518x518 straight-RGBA image (floats in [0, 1]).
    public func generate(rgba: MLXArray, seed: UInt64) -> GenerationResult {
        var timings = GenerationTimings()
        let latent = sampleLatent(rgba: rgba, seed: seed, timings: &timings)
        let (cloud, cells) = decodeGaussians(latent: latent, timings: &timings)
        return GenerationResult(cloud: cloud, timings: timings, occupiedCells: cells, latent: latent)
    }
}
