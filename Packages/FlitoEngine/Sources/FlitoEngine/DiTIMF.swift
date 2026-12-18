import Foundation
import MLX
import MLXNN

// Port of `src/lito/mlx/models/dit_imf.py` + `ConditionEmbedder` from `dit.py`.
// MultiHeadFullSelfDiffusionTransformer (MeanFlow / IMF engine).

/// Embeds conditioning tokens into vector representations with CFG token dropout.
final class ConditionEmbedder: Module {
    let dimCondToken: Int
    let dimHidden: Int
    @ModuleInfo(key: "y_proj") var yProj: Mlp
    @ParameterInfo(key: "y_embedding") var yEmbedding: MLXArray

    init(dimCondToken: Int, dimHidden: Int) {
        self.dimCondToken = dimCondToken
        self.dimHidden = dimHidden
        self._yProj.wrappedValue = Mlp(inFeatures: dimCondToken, hiddenFeatures: dimHidden, outFeatures: dimHidden)
        self._yEmbedding.wrappedValue = zeros([dimCondToken])
        super.init()
    }

    func tokenDrop(_ cond: MLXArray, forceDropIds: MLXArray) -> MLXArray {
        let dropIds = forceDropIds.asType(.bool)
        return MLX.`where`(
            dropIds.expandedDimensions(axis: -1).expandedDimensions(axis: -1),
            yEmbedding, cond)
    }

    func callAsFunction(_ cond: MLXArray, forceDropIds: MLXArray? = nil) -> MLXArray {
        var c = cond
        if let ids = forceDropIds { c = tokenDrop(c, forceDropIds: ids) }
        return yProj(c)
    }
}

/// DiT block with self-attention only; pure prenorm gated by per-channel attn_scale / mlp_scale.
/// (The released IMF checkpoints use norm_type=rmsnorm, use_adaln=false, use_swiglu=true.)
final class FullSelfDiTBlock: Module {
    let dimHidden: Int
    @ModuleInfo var attn: SelfAttentionLayer
    @ModuleInfo var norm1: LitoRMSNorm
    @ModuleInfo var norm2: LitoRMSNorm
    @ParameterInfo(key: "attn_scale") var attnScale: MLXArray
    @ParameterInfo(key: "mlp_scale") var mlpScale: MLXArray
    @ModuleInfo var mlp: SwiGLUFeedForward

    init(dimHidden: Int, numHeads: Int, mlpRatio: Float, useRMSNorm: Bool, useSwiGLU: Bool) {
        precondition(useSwiGLU, "FullSelfDiTBlock currently supports SwiGLU MLPs only")
        self.dimHidden = dimHidden
        self._attn.wrappedValue = SelfAttentionLayer(dimIn: dimHidden, dimQKV: dimHidden, numHeads: numHeads, useRMSNorm: useRMSNorm)
        self._norm1.wrappedValue = LitoRMSNorm(dimHidden, eps: 1e-6)
        self._norm2.wrappedValue = LitoRMSNorm(dimHidden, eps: 1e-6)
        self._attnScale.wrappedValue = zeros([dimHidden])
        self._mlpScale.wrappedValue = zeros([dimHidden])
        self._mlp.wrappedValue = SwiGLUFeedForward(dim: dimHidden, hiddenDim: Int(Float(dimHidden) * mlpRatio))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x + attnScale * attn(norm1(x))
        h = h + mlpScale * mlp(norm2(h))
        return h
    }
}

/// Architecture parameters for the IMF generator (from the converted manifest).
public struct DiTIMFConfig: Codable, Sendable {
    public var numLatent: Int = 8192
    public var dimLatent: Int = 32
    public var dimHidden: Int = 1536
    public var dimCondToken: Int? = 5120
    public var patchSize: Int = 1
    public var numTimeStartTokens: Int = 32
    public var numTimeEndTokens: Int = 32
    public var numTimeDeltaTokens: Int = 32
    public var numCfgScaleTokens: Int = 0
    public var numCfgStartTimeTokens: Int = 0
    public var numCfgEndTimeTokens: Int = 0
    public var useAdalnTimeStart: Bool = false
    public var useAdalnTimeEnd: Bool = false
    public var useAdalnTimeDelta: Bool = false
    public var useAdalnCfgScale: Bool = false
    public var useAdalnCfgStartTime: Bool = false
    public var useAdalnCfgEndTime: Bool = false
    public var numSharedBlocks: Int = 30
    public var numModalityBlocks: Int = 0
    public var numModalities: Int = 1
    public var numSelfHeads: Int = 24
    public var useRmsnorm: Bool = true
    public var useSwiglu: Bool = true
    public var mlpRatio: Float = 4.0
    public var normType: String = "rmsnorm"
    public var dimOutput: Int = 32
}

/// Full-self-attention DiT with concatenated conditioning tokens (MeanFlow / IMF).
final class MultiHeadFullSelfDiffusionTransformer: Module {
    struct CondSpec {
        let name: String
        let isNeeded: Bool
        let useAdaln: Bool
        let numTokens: Int
    }

    let config: DiTIMFConfig
    let numLatentPatch: Int
    let dimLatentIn: Int
    let totalInputCondTokens: Int
    let condSpecs: [CondSpec]
    let useTimeDelta: Bool

    @ModuleInfo(key: "time_embedder_dict") var timeEmbedderDict: [String: SinusoidalEmbedder]
    @ParameterInfo(key: "cond_pos_mtx") var condPosMtx: MLXArray
    @ParameterInfo(key: "pos_mtx") var posMtx: MLXArray
    @ModuleInfo(key: "z_proj") var zProj: Linear
    @ModuleInfo(key: "cond_embedder") var condEmbedder: ConditionEmbedder?
    @ModuleInfo(key: "shared_blocks") var sharedBlocks: [FullSelfDiTBlock]
    @ModuleInfo(key: "modality_final_layers") var modalityFinalLayers: [FinalLayerWithRMSNorm]

    init(_ config: DiTIMFConfig) {
        precondition(config.numLatent % config.patchSize == 0)
        precondition(!(config.useAdalnTimeStart || config.useAdalnTimeEnd || config.useAdalnTimeDelta
            || config.useAdalnCfgScale || config.useAdalnCfgStartTime || config.useAdalnCfgEndTime),
            "adaln is not used by the released IMF checkpoints")
        self.config = config
        self.numLatentPatch = config.numLatent / config.patchSize
        self.dimLatentIn = config.dimLatent * config.patchSize
        self.useTimeDelta = config.numTimeDeltaTokens > 0 || config.useAdalnTimeDelta

        let specs: [CondSpec] = [
            CondSpec(name: "time_start", isNeeded: config.numTimeStartTokens > 0 || config.useAdalnTimeStart,
                     useAdaln: config.useAdalnTimeStart, numTokens: config.numTimeStartTokens),
            CondSpec(name: "time_end", isNeeded: config.numTimeEndTokens > 0 || config.useAdalnTimeEnd,
                     useAdaln: config.useAdalnTimeEnd, numTokens: config.numTimeEndTokens),
            CondSpec(name: "time_delta", isNeeded: config.numTimeDeltaTokens > 0 || config.useAdalnTimeDelta,
                     useAdaln: config.useAdalnTimeDelta, numTokens: config.numTimeDeltaTokens),
            CondSpec(name: "cfg_scale", isNeeded: config.numCfgScaleTokens > 0 || config.useAdalnCfgScale,
                     useAdaln: config.useAdalnCfgScale, numTokens: config.numCfgScaleTokens),
            CondSpec(name: "cfg_start_time", isNeeded: config.numCfgStartTimeTokens > 0 || config.useAdalnCfgStartTime,
                     useAdaln: config.useAdalnCfgStartTime, numTokens: config.numCfgStartTimeTokens),
            CondSpec(name: "cfg_end_time", isNeeded: config.numCfgEndTimeTokens > 0 || config.useAdalnCfgEndTime,
                     useAdaln: config.useAdalnCfgEndTime, numTokens: config.numCfgEndTimeTokens),
        ]
        self.condSpecs = specs
        var embedders: [String: SinusoidalEmbedder] = [:]
        var totalTokens = 0
        for s in specs where s.isNeeded {
            embedders[s.name] = SinusoidalEmbedder(hiddenSize: config.dimHidden, frequencyEmbeddingSize: 256)
            totalTokens += s.numTokens
        }
        self._timeEmbedderDict.wrappedValue = embedders
        self.totalInputCondTokens = totalTokens
        self._condPosMtx.wrappedValue = zeros([max(totalTokens, 1), config.dimHidden])
        self._posMtx.wrappedValue = zeros([numLatentPatch, config.dimHidden])
        self._zProj.wrappedValue = Linear(dimLatentIn, config.dimHidden)
        if let dct = config.dimCondToken {
            self._condEmbedder.wrappedValue = ConditionEmbedder(dimCondToken: dct, dimHidden: config.dimHidden)
        } else {
            self._condEmbedder.wrappedValue = nil
        }
        self._sharedBlocks.wrappedValue = (0..<config.numSharedBlocks).map { _ in
            FullSelfDiTBlock(dimHidden: config.dimHidden, numHeads: config.numSelfHeads,
                             mlpRatio: config.mlpRatio, useRMSNorm: config.useRmsnorm, useSwiGLU: config.useSwiglu)
        }
        self._modalityFinalLayers.wrappedValue = (0..<config.numModalities).map { _ in
            FinalLayerWithRMSNorm(dimInput: config.dimHidden, dimOutput: config.dimOutput * config.patchSize)
        }
    }

    func patchify(_ x: MLXArray) -> MLXArray {
        let (b, n, c) = (x.shape[0], x.shape[1], x.shape[2])
        let p = config.patchSize
        return x.reshaped(b, n / p, p * c)
    }

    func unpatchify(_ x: MLXArray) -> MLXArray {
        let (b, t, pc) = (x.shape[0], x.shape[1], x.shape[2])
        let p = config.patchSize
        return x.reshaped(b, t * p, pc / p)
    }

    func callAsFunction(
        tokens: MLXArray,
        tStart: MLXArray,
        tEnd: MLXArray? = nil,
        cfgScale: MLXArray? = nil,
        cfgStartTime: MLXArray? = nil,
        cfgEndTime: MLXArray? = nil,
        cond: MLXArray? = nil,
        condDropMask: MLXArray? = nil,
        modalityIdxs: [Int]? = nil
    ) -> [MLXArray] {
        let b = tokens.shape[0]
        var cfg = cfgScale
        if var c = cfg {
            c = 1.0 - 1.0 / maximum(c, MLXArray(Float(1.0)).asType(c.dtype))
            cfg = c
        }
        let idxs = modalityIdxs ?? Array(0..<config.numModalities)
        let tDelta: MLXArray? = (tEnd != nil && useTimeDelta) ? (tEnd! - tStart) : nil

        let arrByName: [String: MLXArray?] = [
            "time_start": tStart, "time_end": tEnd, "time_delta": tDelta,
            "cfg_scale": cfg, "cfg_start_time": cfgStartTime, "cfg_end_time": cfgEndTime,
        ]
        var allTimeCondTokens: [MLXArray] = []
        for s in condSpecs where s.isNeeded {
            guard let arrOpt = arrByName[s.name], let arr0 = arrOpt else {
                preconditionFailure("missing input for \(s.name)")
            }
            let arr = broadcast(arr0, to: [b])
            let timeCond = timeEmbedderDict[s.name]!(arr)
            if s.numTokens > 0 {
                let tok = broadcast(timeCond.expandedDimensions(axis: -2),
                                    to: [b, s.numTokens, timeCond.shape.last!])
                allTimeCondTokens.append(tok)
            }
        }
        var condTime: MLXArray? = nil
        if !allTimeCondTokens.isEmpty {
            var ct = allTimeCondTokens.count > 1 ? concatenated(allTimeCondTokens, axis: -2) : allTimeCondTokens[0]
            ct = ct + condPosMtx.expandedDimensions(axis: 0)
            condTime = ct
        }

        var condEmbedded: MLXArray? = nil
        if let c = cond, config.dimCondToken != nil {
            condEmbedded = condEmbedder!(c, forceDropIds: condDropMask)
        }

        var latents = patchify(tokens)
        latents = zProj(latents)
        latents = latents + posMtx.expandedDimensions(axis: 0)

        var seq: [MLXArray] = [latents]
        if let ce = condEmbedded { seq.append(ce) }
        if let ct = condTime { seq.append(ct) }
        var x = seq.count > 1 ? concatenated(seq, axis: -2) : seq[0]

        for block in sharedBlocks { x = block(x) }

        var outs: [MLXArray] = []
        for midx in idxs {
            var modX = x
            // modality_blocks is empty for the released checkpoints
            let modOut = modalityFinalLayers[midx](modX[0..., 0..<numLatentPatch])
            modX = modOut
            outs.append(unpatchify(modX))
        }
        return outs
    }
}
