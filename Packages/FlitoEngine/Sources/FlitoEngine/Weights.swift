import Foundation
import MLX
import MLXNN

/// Loading converted FLiTo weights (safetensors) into MLX Swift modules with strict key/shape checks.
public enum WeightLoader {
    public enum LoadError: Error, CustomStringConvertible {
        case missingFile(URL)
        case keyMismatch(String)

        public var description: String {
            switch self {
            case .missingFile(let url): return "missing weights file: \(url.path)"
            case .keyMismatch(let msg): return "weight key mismatch: \(msg)"
            }
        }
    }

    /// Loads a safetensors file into `module`, verifying that every key is used and every model key is set.
    @discardableResult
    public static func load(_ module: Module, from url: URL) throws -> Int {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw LoadError.missingFile(url)
        }
        let arrays = try loadArrays(url: url)
        do {
            try module.update(
                parameters: ModuleParameters.unflattened(arrays),
                verify: [.allModelKeysSet, .noUnusedKeys, .shapeMismatch])
        } catch {
            throw LoadError.keyMismatch("\(url.lastPathComponent): \(error)")
        }
        eval(module.parameters().flattenedValues())
        return arrays.count
    }

    /// Casts all parameters of `module` to `dtype` (e.g. fp16 compute, matching Apple's MLX path).
    public static func cast(_ module: Module, to dtype: DType) {
        let casted = module.mapParameters { $0.asType(dtype) }
        module.update(parameters: casted)
        eval(module.parameters().flattenedValues())
    }
}

/// Minimal manifest decoding shared by engine + tests.
public struct FlitoManifest: Codable, Sendable {
    public struct Defaults: Codable, Sendable {
        public var inferenceMode: String
        public var samplingSteps: Int
        public var odeSamplingMethod: String
        public var cfgScale: Float
        public var condPx: Int
        public var displayName: String?
        public var iteration: Int?
    }

    public struct Recipe: Codable, Sendable {
        public var generator: String?
        public var engine: String
        public var method: String
        public var steps: Int
        public var useEma: Bool
        public var cfgScale: Float
        public var initCoordSrc: String?
    }

    public struct Latent: Codable, Sendable {
        public var numLatent: Int
        public var dimLatent: Int
        public var tEps: Float
        public var latentStd: Float
        public var latentMean: Float
    }

    public var format: String
    public var sourceCheckpoint: String
    public var recipe: Recipe
    public var defaults: Defaults
    public var latent: Latent
    public var velocityEstimator: VelocityEstimator
    public var spatialDino: SpatialDino
    public var gaussianDecoder: GaussianDecoderEntry

    public struct SpatialDino: Codable, Sendable {
        public var arch: SpatialDINOConfig
    }

    public struct GaussianDecoderEntry: Codable, Sendable {
        public var arch: GaussianDecoderConfig
    }

    public var voxelDecoder: VoxelDecoderEntry

    public struct VoxelDecoderEntry: Codable, Sendable {
        public var arch: VoxelDecoderConfig
    }

    /// Optional SDF-mesh decoder (`mesh_decoder.safetensors`); absent in older converted weight folders.
    public var meshDecoder: MeshDecoderEntry?

    public struct MeshDecoderEntry: Codable, Sendable {
        public var arch: MeshDecoderConfig
        public var file: String?
    }

    public struct VelocityEstimator: Codable, Sendable {
        public var usesEma: Bool
        public var arch: Arch

        public struct Arch: Codable, Sendable {
            public var kind: String
            public var numLatent: Int
            public var dimLatent: Int
            public var dimHidden: Int
            public var dimCondToken: Int?
            public var patchSize: Int
            public var numSelfHeads: Int
            public var useRmsnorm: Bool?
            public var useSwiglu: Bool?
            public var mlpRatio: Float?
            public var normType: String?
            public var dimOutput: Int?
            // imf
            public var numTimeStartTokens: Int?
            public var numTimeEndTokens: Int?
            public var numTimeDeltaTokens: Int?
            public var numCfgScaleTokens: Int?
            public var numCfgStartTimeTokens: Int?
            public var numCfgEndTimeTokens: Int?
            public var useAdalnTimeStart: Bool?
            public var useAdalnTimeEnd: Bool?
            public var useAdalnTimeDelta: Bool?
            public var useAdalnCfgScale: Bool?
            public var useAdalnCfgStartTime: Bool?
            public var useAdalnCfgEndTime: Bool?
            public var numSharedBlocks: Int?
            public var numModalityBlocks: Int?
            public var numModalities: Int?
            // fm
            public var numBlocks: Int?
            public var fourierEmbed: FourierEmbedConfig?
            public var hasPosProj: Bool?
            public var initPosEmbDim: Int?
        }

        public struct FourierEmbedConfig: Codable, Sendable {
            public var dimPos: Int
            public var includeInput: Bool
            public var minFreqLog2: Float
            public var maxFreqLog2: Float
            public var numFreqs: Int
            public var logSampling: Bool
        }
    }

    public static func load(from url: URL) throws -> FlitoManifest {
        let data = try Data(contentsOf: url)
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        return try dec.decode(FlitoManifest.self, from: data)
    }
}
