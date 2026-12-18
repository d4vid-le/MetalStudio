import Foundation
import MLX
import MLXNN

// Port of `src/lito/mlx/models/dit.py` — flow-matching DiffusionTransformer (cross-attention DiT).

@inline(__always)
func pixartModulate(_ x: MLXArray, shift: MLXArray, scale: MLXArray) -> MLXArray {
    x * (1 + scale) + shift
}

public struct DiTFMConfig: Codable, Sendable {
    public var numLatent: Int = 8192
    public var dimLatent: Int = 32
    public var dimHidden: Int = 1152
    public var dimCondToken: Int? = 5120
    public var patchSize: Int = 1
    public var numBlocks: Int = 28
    public var numSelfHeads: Int = 16
    public var useRmsnorm: Bool = true
    public var useSwiglu: Bool = true
    public var mlpRatio: Float = 4.0
    public var dimOutput: Int = 32
    public var fourierEmbed: FlitoManifest.VelocityEstimator.FourierEmbedConfig?
    public var hasPosProj: Bool = true
    public var initPosEmbDim: Int? = 1152
}

/// DiT block with adaLN modulation, self-attention, cross-attention on cond tokens, and SwiGLU MLP.
final class DiTBlock: Module {
    let dimHidden: Int
    let dimCondToken: Int?

    @ModuleInfo var attn: SelfAttentionLayer
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "cross_attn") var crossAttn: CrossAttentionLayer?
    @ModuleInfo(key: "norm2") var norm2: LayerNorm?
    @ModuleInfo var mlp: SwiGLUFeedForward
    @ParameterInfo(key: "scale_shift_table") var scaleShiftTable: MLXArray

    init(dimHidden: Int, dimCondToken: Int?, numHeads: Int, mlpRatio: Float = 4.0,
         useRmsNorm: Bool = true, useSwiGLU: Bool = false) {
        self.dimHidden = dimHidden
        self.dimCondToken = dimCondToken
        self._attn.wrappedValue = SelfAttentionLayer(
            dimIn: dimHidden, dimQKV: dimHidden, numHeads: numHeads, useRMSNorm: useRmsNorm)
        self._norm1.wrappedValue = LayerNorm(dimensions: dimHidden, eps: 1e-6, affine: false)
        if let dct = dimCondToken {
            self._crossAttn.wrappedValue = CrossAttentionLayer(
                dimQ: dimHidden, dimKV: dct, dimQKV: dimHidden, numHeads: numHeads, useRMSNorm: useRmsNorm)
            self._norm2.wrappedValue = LayerNorm(dimensions: dimHidden, eps: 1e-6, affine: false)
        } else {
            self._crossAttn.wrappedValue = nil
            self._norm2.wrappedValue = nil
        }
        precondition(useSwiGLU, "DiTBlock port supports SwiGLU MLPs")
        self._mlp.wrappedValue = SwiGLUFeedForward(dim: dimHidden, hiddenDim: Int(Float(dimHidden) * mlpRatio))
        self._scaleShiftTable.wrappedValue = zeros([6, dimHidden])
        super.init()
    }

    func callAsFunction(_ x: MLXArray, y: MLXArray?, t: MLXArray) -> MLXArray {
        let b = x.shape[0]
        let mod = scaleShiftTable.expandedDimensions(axis: 0) + t.reshaped(b, 6, dimHidden)  // (b,6,d)
        let shiftMsa = mod[0..., 0..<1, 0...]
        let scaleMsa = mod[0..., 1..<2, 0...]
        let gateMsa = mod[0..., 2..<3, 0...]
        let shiftMlp = mod[0..., 3..<4, 0...]
        let scaleMlp = mod[0..., 4..<5, 0...]
        let gateMlp = mod[0..., 5..<6, 0...]

        var h = x + gateMsa * attn(pixartModulate(norm1(x), shift: shiftMsa, scale: scaleMsa))
        if let y, dimCondToken != nil {
            h = h + crossAttn!(h, keyValue: y)
            h = norm2!(h)
        }
        h = h + gateMlp * mlp(pixartModulate(h, shift: shiftMlp, scale: scaleMlp))
        return h
    }
}

/// Flow-matching velocity decoder (cross-attention DiT).
final class DiffusionTransformer: Module {
    let config: DiTFMConfig
    let numLatentPatch: Int
    let dimLatentIn: Int

    @ModuleInfo(key: "z_proj") var zProj: Linear
    @ModuleInfo(key: "z_proj_ln") var zProjLn: LayerNorm
    @ModuleInfo(key: "pos_proj") var posProj: Linear?
    @ParameterInfo(key: "pos_mtx") var posMtx: MLXArray
    @ModuleInfo(key: "t_embedder") var tEmbedder: FourierEmbed
    @ModuleInfo(key: "t_proj_linear1") var tProjLinear1: Linear
    @ModuleInfo(key: "t_proj_linear2") var tProjLinear2: Linear
    @ModuleInfo(key: "t0_proj_linear") var t0ProjLinear: Linear
    @ModuleInfo(key: "cond_embedder") var condEmbedder: ConditionEmbedder?
    @ModuleInfo(key: "blocks") var blocks: [DiTBlock]
    @ModuleInfo(key: "final_layer") var finalLayer: FinalLayer

    init(_ config: DiTFMConfig) {
        self.config = config
        self.numLatentPatch = config.numLatent / config.patchSize
        self.dimLatentIn = config.dimLatent * config.patchSize
        self._zProj.wrappedValue = Linear(dimLatentIn, config.dimHidden)
        self._zProjLn.wrappedValue = LayerNorm(dimensions: config.dimHidden, eps: 1e-6)
        if config.hasPosProj {
            self._posProj.wrappedValue = Linear(config.initPosEmbDim ?? config.dimHidden, config.dimHidden)
        } else {
            self._posProj.wrappedValue = nil
        }
        self._posMtx.wrappedValue = zeros([numLatentPatch, config.dimHidden])
        let fc = config.fourierEmbed ?? FlitoManifest.VelocityEstimator.FourierEmbedConfig(
            dimPos: 1, includeInput: false, minFreqLog2: 0, maxFreqLog2: 12, numFreqs: 32, logSampling: true)
        let tEmb = FourierEmbed(
            dimPos: fc.dimPos, includeInput: fc.includeInput, minFreqLog2: fc.minFreqLog2,
            maxFreqLog2: fc.maxFreqLog2, numFreqs: fc.numFreqs, logSampling: fc.logSampling)
        self._tEmbedder.wrappedValue = tEmb
        self._tProjLinear1.wrappedValue = Linear(tEmb.dimOut, config.dimHidden, bias: true)
        self._tProjLinear2.wrappedValue = Linear(config.dimHidden, config.dimHidden, bias: true)
        self._t0ProjLinear.wrappedValue = Linear(config.dimHidden, 6 * config.dimHidden, bias: true)
        let dimCondBlock: Int? = config.dimCondToken != nil ? config.dimHidden : nil
        if let dct = config.dimCondToken {
            self._condEmbedder.wrappedValue = ConditionEmbedder(dimCondToken: dct, dimHidden: config.dimHidden)
        } else {
            self._condEmbedder.wrappedValue = nil
        }
        self._blocks.wrappedValue = (0..<config.numBlocks).map { _ in
            DiTBlock(dimHidden: config.dimHidden, dimCondToken: dimCondBlock, numHeads: config.numSelfHeads,
                     mlpRatio: config.mlpRatio, useRmsNorm: config.useRmsnorm, useSwiGLU: config.useSwiglu)
        }
        self._finalLayer.wrappedValue = FinalLayer(
            dimInput: config.dimHidden, dimOutput: config.dimOutput * config.patchSize,
            dimCondFeature: config.dimHidden)
        super.init()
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

    func callAsFunction(_ tokens: MLXArray, t: MLXArray, cond: MLXArray? = nil,
                        condDropIds: MLXArray? = nil) -> MLXArray {
        var tEmb = tEmbedder(t.expandedDimensions(axis: -1))  // (b, t_emb_dim)
        tEmb = silu(tProjLinear1(tEmb))
        tEmb = tProjLinear2(tEmb)
        let t0 = t0ProjLinear(silu(tEmb))  // (b, 6*d)

        var condEmbedded: MLXArray? = nil
        if let c = cond, config.dimCondToken != nil {
            condEmbedded = condEmbedder!(c, forceDropIds: condDropIds)
        }

        var latents = config.patchSize > 1 ? patchify(tokens) : tokens
        latents = zProj(latents)
        latents = zProjLn(latents)
        let posEmbed = (config.hasPosProj && posProj != nil) ? posProj!(posMtx) : posMtx
        latents = latents + posEmbed.expandedDimensions(axis: 0)

        for block in blocks {
            latents = block(latents, y: condEmbedded, t: t0)
        }
        var out = finalLayer(latents, condFeature: tEmb)
        out = unpatchify(out)
        return out
    }

    func forwardWithCFG(_ tokens: MLXArray, t: MLXArray, cond: MLXArray?, cfgScale: Float,
                        condDropIds: MLXArray?) -> MLXArray {
        let half = tokens[0..<(tokens.shape[0] / 2)]
        let combined = concatenated([half, half], axis: 0)
        let modelOut = callAsFunction(combined, t: t, cond: cond, condDropIds: condDropIds)
        let mid = modelOut.shape[0] / 2
        let condEps = modelOut[0..<mid]
        let uncondEps = modelOut[mid...]
        let halfEps = uncondEps + cfgScale * (condEps - uncondEps)
        return concatenated([halfEps, halfEps], axis: 0)
    }
}
