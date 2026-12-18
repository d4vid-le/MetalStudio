import Foundation
import MLX

/// Timing breakdown of one generation, in seconds.
public struct GenerationTimings: Sendable, Codable {
    public var conditioning: Double
    public var sampling: Double
    public var voxelDecode: Double
    public var gaussianDecode: Double
    public var postprocess: Double
    public var total: Double { conditioning + sampling + voxelDecode + gaussianDecode + postprocess }

    public init(conditioning: Double = 0, sampling: Double = 0, voxelDecode: Double = 0,
                gaussianDecode: Double = 0, postprocess: Double = 0) {
        self.conditioning = conditioning
        self.sampling = sampling
        self.voxelDecode = voxelDecode
        self.gaussianDecode = gaussianDecode
        self.postprocess = postprocess
    }
}

public struct GenerationResult: @unchecked Sendable {
    public var cloud: GaussianCloud
    public var timings: GenerationTimings
    public var occupiedCells: Int
    public var latent: MLXArray  // (1, numLatent, dimLatent) unnormalized
}

public enum FlitoError: Error, CustomStringConvertible {
    case unsupportedEngine(String)
    case badInputShape([Int])
    case meshDecoderUnavailable
    case emptyMesh
    public var description: String {
        switch self {
        case .unsupportedEngine(let e): return "unsupported sampler engine '\(e)'"
        case .badInputShape(let s): return "expected RGBA input of shape (518, 518, 4), got \(s)"
        case .meshDecoderUnavailable:
            return "this model folder has no SDF mesh decoder (mesh_decoder.safetensors) — reconvert the checkpoint with tools/convert_weights.py"
        case .emptyMesh:
            return "the SDF mesh decoder found no surface for these tokens"
        }
    }
}

enum VelocityEngine {
    case imf(MultiHeadFullSelfDiffusionTransformer)
    case fm(DiffusionTransformer)
}

/// End-to-end native FLiTo image-to-3D pipeline (pure Swift + MLX Swift).
public final class FlitoPipeline: @unchecked Sendable {
    public let manifest: FlitoManifest
    public let weightsDir: URL

    let spatialDino: MLXSpatialDinov2
    let velocityEngine: VelocityEngine
    let gaussianDecoder: MLXGaussianDecoderXv
    let voxelDecoder: SSLatentDecoder
    let sparseStructureDecoder: SparseStructureDecoder
    /// Lazily loaded on first `generateMesh` call so splat generation does not pay for it.
    private var meshDecoder: MeshDecoderV2?

    /// Loads a converted weights directory (manifest.json + *.safetensors).
    public init(weightsDir: URL) throws {
        self.weightsDir = weightsDir
        let manifest = try FlitoManifest.load(from: weightsDir.appendingPathComponent("manifest.json"))
        self.manifest = manifest

        // Spatial DINO (fp32)
        self.spatialDino = MLXSpatialDinov2(manifest.spatialDino.arch)
        try WeightLoader.load(spatialDino, from: weightsDir.appendingPathComponent("spatial_dino.safetensors"))

        // Velocity estimator (fp16 compute like Apple's MLX path)
        let arch = manifest.velocityEstimator.arch
        switch manifest.recipe.engine {
        case "imf":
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
            self.velocityEngine = .imf(vel)
        case "fm":
            var cfg = DiTFMConfig()
            cfg.numLatent = arch.numLatent
            cfg.dimLatent = arch.dimLatent
            cfg.dimHidden = arch.dimHidden
            cfg.dimCondToken = arch.dimCondToken
            cfg.patchSize = arch.patchSize
            cfg.numBlocks = arch.numBlocks ?? 28
            cfg.numSelfHeads = arch.numSelfHeads
            cfg.useRmsnorm = arch.useRmsnorm ?? true
            cfg.useSwiglu = arch.useSwiglu ?? true
            cfg.mlpRatio = arch.mlpRatio ?? 4.0
            cfg.dimOutput = arch.dimOutput ?? arch.dimLatent
            cfg.fourierEmbed = arch.fourierEmbed
            cfg.hasPosProj = arch.hasPosProj ?? false
            cfg.initPosEmbDim = arch.initPosEmbDim
            let vel = DiffusionTransformer(cfg)
            try WeightLoader.load(vel, from: weightsDir.appendingPathComponent("velocity_estimator.safetensors"))
            WeightLoader.cast(vel, to: .float16)
            self.velocityEngine = .fm(vel)
        default:
            throw FlitoError.unsupportedEngine(manifest.recipe.engine)
        }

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
        let condTokens = spatialDino(premultipliedRGB: rgbNCHW, alpha: alphaNCHW)  // (1, 1374, 5120) fp32
        eval(condTokens)
        timings.conditioning = Date().timeIntervalSince(t0)

        let t1 = Date()
        let latentCfg = manifest.latent
        let steps = manifest.recipe.steps
        let cfgScale = manifest.recipe.cfgScale
        let method = manifest.recipe.method
        let b = 1
        let latent: MLXArray

        switch velocityEngine {
        case .imf(let model):
            // MeanFlow Euler loop (inference_sample_latent_imf_mlx)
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
                let outs = model(
                    tokens: x.asType(.float16), tStart: tStart, tEnd: tEnd,
                    cfgScale: cfgScaleArr, cfgStartTime: cfgStartArr, cfgEndTime: cfgEndArr,
                    cond: cond16, condDropMask: nil, modalityIdxs: [0])
                let u = outs[0].asType(.float32)
                let h = (tEnd - tStart).asType(.float32).reshaped(b, 1, 1)
                x = x + h * u
                eval(x)
            }
            latent = x * latentCfg.latentStd + latentCfg.latentMean

        case .fm(let model):
            // Flow-matching ODE loop (inference_sample_latent_mlx): euler or heun
            let useCfg = cfgScale > 1.0
            MLX.seed(seed)
            var x = MLX.normal([b, latentCfg.numLatent, latentCfg.dimLatent])
            var condIn = condTokens.asType(.float16)
            var dropIds: MLXArray? = nil
            if useCfg {
                x = concatenated([x, x], axis: 0)
                condIn = concatenated([condIn, condIn], axis: 0)
                dropIds = MLXArray([Bool](repeating: false, count: b) + [Bool](repeating: true, count: b))
            }
            let bb = x.shape[0]
            let tsArr: [Float] = linspace(latentCfg.tEps, Float(1.0), count: steps + 1).asArray(Float.self)
            func velocity(_ tVal: Float, _ xVal: MLXArray) -> MLXArray {
                let tArr = MLXArray(Array(repeating: tVal, count: bb)).asType(.float16)
                if useCfg {
                    return model.forwardWithCFG(
                        xVal.asType(.float16), t: tArr, cond: condIn, cfgScale: cfgScale, condDropIds: dropIds
                    ).asType(.float32)
                }
                return model(xVal.asType(.float16), t: tArr, cond: condIn, condDropIds: nil).asType(.float32)
            }
            if method.hasPrefix("heun") {
                for i in 0..<steps {
                    let dxdt = velocity(tsArr[i], x)
                    let h = tsArr[i + 1] - tsArr[i]
                    let xNew = x + h * dxdt
                    let dxdtNew = velocity(tsArr[i + 1], xNew)
                    x = x + (h * 0.5) * (dxdt + dxdtNew)
                    eval(x)
                }
            } else {
                for i in 0..<steps {
                    let dxdt = velocity(tsArr[i], x)
                    let h = tsArr[i + 1] - tsArr[i]
                    x = x + h * dxdt
                    eval(x)
                }
            }
            if useCfg {
                x = x[0..<b]
            }
            latent = x * latentCfg.latentStd + latentCfg.latentMean
        }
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

        // Occupied cells -> init_coord: nonzero in (x, y, z) order, cell centers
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

    // MARK: SDF mesh (GLB)

    /// True when this model folder includes the SDF mesh decoder weights.
    public var hasMeshDecoder: Bool {
        guard let md = manifest.meshDecoder else { return false }
        let url = weightsDir.appendingPathComponent(md.file ?? "mesh_decoder.safetensors")
        return FileManager.default.fileExists(atPath: url.path)
    }

    private func loadMeshDecoder() throws -> MeshDecoderV2 {
        if let meshDecoder { return meshDecoder }
        guard let md = manifest.meshDecoder else { throw FlitoError.meshDecoderUnavailable }
        let url = weightsDir.appendingPathComponent(md.file ?? "mesh_decoder.safetensors")
        guard FileManager.default.fileExists(atPath: url.path) else { throw FlitoError.meshDecoderUnavailable }
        let decoder = MeshDecoderV2(md.arch)
        try WeightLoader.load(decoder, from: url)
        meshDecoder = decoder
        return decoder
    }

    /// Occupied 64^3 cells (i, j, k), lexicographic (x slowest), as flat Int32 triples.
    public func occupiedCells(latent: MLXArray) -> [Int32] {
        let ss = voxelDecoder(latent)
        let logits = sparseStructureDecoder(ss)
        let grid = sigmoid(logits)
        eval(grid)
        let g: [Float] = grid.asArray(Float.self)
        let res = 64
        var cells = [Int32]()
        cells.reserveCapacity(8192 * 3)
        for x in 0..<res {
            for y in 0..<res {
                for z in 0..<res {
                    if g[((z * res) + y) * res + x] >= 0.5 {
                        cells.append(Int32(x))
                        cells.append(Int32(y))
                        cells.append(Int32(z))
                    }
                }
            }
        }
        return cells
    }

    /// Decodes the latent tokens into LiTo's FlexiCubes SDF mesh (GLB) with vertex colours baked from
    /// the Gaussians. Pure Swift: `MeshDecoder_v2` -> box FlexiCubes -> 8-NN colour -> glTF 2.0 GLB.
    /// - Parameters:
    ///   - latent: (1, numLatent, dimLatent) unnormalized tokens (the same latent as the Gaussians).
    ///   - cloud: the Gaussians decoded from the same latent (for vertex colours).
    ///   - yUp: rotate LiTo's Z-up frame to glTF's Y-up frame so the GLB imports upright.
    public func generateMesh(latent: MLXArray, cloud: GaussianCloud, yUp: Bool = true) throws -> SDFMeshOutput {
        let decoder = try loadMeshDecoder()
        var timings = MeshDecodeTimings()
        let cells = occupiedCells(latent: latent)
        let n = cells.count / 3
        guard n > 0 else { throw FlitoError.emptyMesh }
        let (features, voxelCoords) = decoder.forwardFeatures(latent: latent, cells: cells, timing: &timings)
        let t1 = Date()
        let feats: [Float] = features.asArray(Float.self)
        let extracted = MeshExtraction.extract(
            features: feats, voxelCoords: voxelCoords,
            resolution: decoder.config.gridSize * 4, useColor: decoder.config.modelVertexNormal)
        timings.extract = Date().timeIntervalSince(t1)
        guard extracted.faceCount > 0 else { throw FlitoError.emptyMesh }
        let t2 = Date()
        let gc = MeshPostprocess.gaussianColors(cloud: cloud)
        let rgb = MeshPostprocess.bakeVertexRGB(
            vertices: extracted.vertices, gaussianXYZ: gc.xyz, gaussianRGB: gc.rgb, opacity: gc.opacity)
        timings.color = Date().timeIntervalSince(t2)
        let t3 = Date()
        let glb = GLBWriter.write(vertices: extracted.vertices, faces: extracted.faces, vertexRGB: rgb, yUp: yUp)
        timings.glb = Date().timeIntervalSince(t3)
        return SDFMeshOutput(
            glb: glb, vertices: extracted.vertices, faces: extracted.faces, vertexRGB: rgb,
            timings: timings, numCells: n, numVoxels: features.shape[0])
    }

    /// Full generation from a preprocessed 518x518 straight-RGBA image (floats in [0, 1]).
    /// `progress` is called from the worker thread at stage boundaries ("conditioning", "sampling", "decoding").
    public func generate(rgba: MLXArray, seed: UInt64, progress: (@Sendable (String) -> Void)? = nil) -> GenerationResult {
        var timings = GenerationTimings()
        progress?("conditioning")
        let latent = sampleLatent(rgba: rgba, seed: seed, timings: &timings)
        progress?("decoding")
        let (cloud, cells) = decodeGaussians(latent: latent, timings: &timings)
        return GenerationResult(cloud: cloud, timings: timings, occupiedCells: cells, latent: latent)
    }
}
