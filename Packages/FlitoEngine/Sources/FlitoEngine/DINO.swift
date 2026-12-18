import Foundation
import MLX
import MLXNN

// Port of `src/lito/mlx/models/dino.py` — DINOv2 ViT backbone (inference only).

/// 14x14 stride-14 conv turning an NCHW image into patch tokens.
final class PatchEmbed: Module {
    let inChannels: Int
    let embedDim: Int
    let patchSize: Int
    @ModuleInfo(key: "proj") var proj: Conv2d

    init(inChannels: Int, embedDim: Int, patchSize: Int) {
        self.inChannels = inChannels
        self.embedDim = embedDim
        self.patchSize = patchSize
        self._proj.wrappedValue = Conv2d(
            inputChannels: inChannels, outputChannels: embedDim,
            kernelSize: IntOrPair(patchSize), stride: IntOrPair(patchSize))
        super.init()
    }

    /// - Parameter x: NCHW (b, c, h, w)
    /// - Returns: (b, ph*pw, embed_dim)
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.shape[0]
        let ph = x.shape[2] / patchSize
        let pw = x.shape[3] / patchSize
        let nhwc = x.transposed(0, 2, 3, 1)
        let y = proj(nhwc)
        return y.reshaped(b, ph * pw, embedDim)
    }
}

/// One DINOv2 ViT block: prenorm + LayerScale on both residual branches, exact GELU MLP.
final class DinoBlock: Module {
    let embedDim: Int
    let numHeads: Int
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo var attn: SelfAttentionLayer
    @ModuleInfo(key: "ls1") var ls1: LayerScale
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo var mlp: MlpExactGelu
    @ModuleInfo(key: "ls2") var ls2: LayerScale

    init(embedDim: Int, numHeads: Int, mlpRatio: Float = 4.0, eps: Float = 1e-6) {
        self.embedDim = embedDim
        self.numHeads = numHeads
        self._norm1.wrappedValue = LayerNorm(dimensions: embedDim, eps: eps, affine: true)
        self._attn.wrappedValue = SelfAttentionLayer(
            dimIn: embedDim, dimQKV: embedDim, numHeads: numHeads, useRMSNorm: false, addBias: true)
        self._ls1.wrappedValue = LayerScale(dim: embedDim)
        self._norm2.wrappedValue = LayerNorm(dimensions: embedDim, eps: eps, affine: true)
        self._mlp.wrappedValue = MlpExactGelu(
            inFeatures: embedDim, hiddenFeatures: Int(Float(embedDim) * mlpRatio), outFeatures: embedDim)
        self._ls2.wrappedValue = LayerScale(dim: embedDim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x + ls1(attn(norm1(x)))
        h = h + ls2(mlp(norm2(h)))
        return h
    }
}

/// DINOv2 ViT backbone with optional register tokens; pos_embed is prebaked for (targetPH, targetPW).
final class MLXDinoViT: Module {
    let embedDim: Int
    let patchSize: Int
    let numHeads: Int
    let numBlocks: Int
    let numRegisterTokens: Int
    let targetPH: Int
    let targetPW: Int

    @ModuleInfo(key: "patch_embed") var patchEmbed: PatchEmbed
    @ParameterInfo(key: "cls_token") var clsToken: MLXArray
    @ParameterInfo(key: "register_tokens") var registerTokens: MLXArray?
    @ParameterInfo(key: "pos_embed") var posEmbed: MLXArray
    @ModuleInfo(key: "blocks") var blocks: [DinoBlock]
    @ModuleInfo(key: "norm") var norm: LayerNorm

    init(embedDim: Int, patchSize: Int, numHeads: Int, numBlocks: Int, numRegisterTokens: Int,
         targetPH: Int, targetPW: Int, mlpRatio: Float = 4.0, eps: Float = 1e-6) {
        self.embedDim = embedDim
        self.patchSize = patchSize
        self.numHeads = numHeads
        self.numBlocks = numBlocks
        self.numRegisterTokens = numRegisterTokens
        self.targetPH = targetPH
        self.targetPW = targetPW
        self._patchEmbed.wrappedValue = PatchEmbed(inChannels: 3, embedDim: embedDim, patchSize: patchSize)
        self._clsToken.wrappedValue = zeros([1, 1, embedDim])
        self._registerTokens.wrappedValue = numRegisterTokens > 0 ? zeros([1, numRegisterTokens, embedDim]) : nil
        self._posEmbed.wrappedValue = zeros([1, 1 + targetPH * targetPW, embedDim])
        self._blocks.wrappedValue = (0..<numBlocks).map { _ in
            DinoBlock(embedDim: embedDim, numHeads: numHeads, mlpRatio: mlpRatio, eps: eps)
        }
        self._norm.wrappedValue = LayerNorm(dimensions: embedDim, eps: eps, affine: true)
        super.init()
    }

    func prepareTokens(_ x: MLXArray) -> MLXArray {
        let b = x.shape[0]
        let ph = x.shape[2] / patchSize
        let pw = x.shape[3] / patchSize
        precondition(ph == targetPH && pw == targetPW,
                     "input grid (\(ph)x\(pw)) does not match prebaked pos_embed grid (\(targetPH)x\(targetPW))")
        let patches = patchEmbed(x)
        var cls = broadcast(clsToken, to: [b, 1, embedDim])
        let clsPE = posEmbed[0..., 0..<1]
        let patchPE = posEmbed[0..., 1...]
        cls = cls + clsPE
        let patched = patches + patchPE
        if numRegisterTokens > 0 {
            let regs = broadcast(registerTokens!, to: [b, numRegisterTokens, embedDim])
            return concatenated([cls, regs, patched], axis: 1)
        }
        return concatenated([cls, patched], axis: 1)
    }

    /// Returns (x_prenorm, x_norm) where x_norm is post final-norm (b, 1+num_reg+ph*pw, d).
    func callAsFunction(_ x: MLXArray) -> (prenorm: MLXArray, normed: MLXArray) {
        var tokens = prepareTokens(x)
        for block in blocks { tokens = block(tokens) }
        return (tokens, norm(tokens))
    }

    func getIntermediateLayers(_ x: MLXArray, layerIdxs: [Int]) -> [MLXArray] {
        let idxSet = Set(layerIdxs.map { $0 % numBlocks })
        var captured: [Int: MLXArray] = [:]
        var tokens = prepareTokens(x)
        for (i, block) in blocks.enumerated() {
            tokens = block(tokens)
            if idxSet.contains(i) { captured[i] = tokens }
        }
        return layerIdxs.map { captured[$0 % numBlocks]! }
    }
}

/// Mirrors `lito.models.dino.Dinov2`: ImageNet normalize, intermediate layers, optional final norm, slicing.
final class MLXDinov2: Module {
    let featureDim: Int
    let patchSize: Int
    let numLayers: Int
    let numClsTokens = 1
    let numRegisterTokens: Int
    let normalize: Bool
    let layerIdxs: [Int]

    @ModuleInfo(key: "model") var model: MLXDinoViT

    init(embedDim: Int, patchSize: Int, numHeads: Int, numBlocks: Int, numRegisterTokens: Int,
         targetPH: Int, targetPW: Int, layerIdxs: [Int], normalize: Bool = false,
         mlpRatio: Float = 4.0, eps: Float = 1e-6) {
        self.featureDim = embedDim
        self.patchSize = patchSize
        self.numLayers = numBlocks
        self.numRegisterTokens = numRegisterTokens
        self.normalize = normalize
        self.layerIdxs = layerIdxs.map { $0 % numBlocks }
        self._model.wrappedValue = MLXDinoViT(
            embedDim: embedDim, patchSize: patchSize, numHeads: numHeads, numBlocks: numBlocks,
            numRegisterTokens: numRegisterTokens, targetPH: targetPH, targetPW: targetPW,
            mlpRatio: mlpRatio, eps: eps)
        super.init()
    }

    struct Output {
        var clsTokens: [MLXArray]
        var regTokens: [MLXArray]
        var patchTokens: [MLXArray]
        var ph: Int
        var pw: Int
    }

    /// - Parameter premultipliedRGB: NCHW (b, 3, h, w) in [0, 1]
    func callAsFunction(_ premultipliedRGB: MLXArray) -> Output {
        let x = imagenetNormalizeNCHW(premultipliedRGB)
        let ph = premultipliedRGB.shape[2] / patchSize
        let pw = premultipliedRGB.shape[3] / patchSize
        var outputs = model.getIntermediateLayers(x, layerIdxs: layerIdxs)
        if normalize { outputs = outputs.map { model.norm($0) } }
        let nExtra = numClsTokens + numRegisterTokens
        let cls = outputs.map { $0[0..., 0..<numClsTokens] }
        let reg = outputs.map { $0[0..., numClsTokens..<nExtra] }
        let patch = outputs.map { $0[0..., nExtra...] }
        return Output(clsTokens: cls, regTokens: reg, patchTokens: patch, ph: ph, pw: pw)
    }
}

let imagenetMean: [Float] = [0.485, 0.456, 0.406]
let imagenetStd: [Float] = [0.229, 0.224, 0.225]

func imagenetNormalizeNCHW(_ x: MLXArray) -> MLXArray {
    let mean = MLXArray(imagenetMean).reshaped(1, 3, 1, 1)
    let std = MLXArray(imagenetStd).reshaped(1, 3, 1, 1)
    return (x - mean) / std
}

/// Non-affine LayerNorm over the last axis (eps 1e-5), like torch F.layer_norm(x, x.shape[-1:]).
func layerNormNonaffine(_ x: MLXArray, eps: Float = 1e-5) -> MLXArray {
    let mean = x.mean(axis: -1, keepDims: true)
    let centered = x - mean
    let v = (centered * centered).mean(axis: -1, keepDims: true)
    return centered * rsqrt(v + eps)
}
