import Foundation
import MLX
import MLXNN

// Port of `src/lito/mlx/models/layers.py` (Apple ml-flito, research use only).
// Inference-only. Parameter names match the converted safetensors keys 1:1.

@inline(__always)
func modulate(_ x: MLXArray, shift: MLXArray, scale: MLXArray) -> MLXArray {
    x * (1 + scale.expandedDimensions(axis: 1)) + shift.expandedDimensions(axis: 1)
}

@inline(__always)
func geluTanh(_ x: MLXArray) -> MLXArray {
    0.5 * x * (1.0 + tanh(sqrt(2.0 / Float.pi) * (x + 0.044715 * x * x * x)))
}

/// Root Mean Square Layer Normalization with a `scale` parameter (not `weight`).
/// Internal compute runs in fp32 to avoid fp16 overflow/underflow.
final class LitoRMSNorm: Module {
    let eps: Float
    let d: Int
    @ParameterInfo(key: "scale") var scale: MLXArray

    init(_ d: Int, eps: Float = 1e-8) {
        self.d = d
        self.eps = eps
        self._scale.wrappedValue = MLXArray.ones([d])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let inDtype = x.dtype
        let xf: MLXArray = inDtype != .float32 ? x.asType(.float32) : x
        let xNormed = xf * rsqrt((xf * xf).mean(axis: -1, keepDims: true) + eps)
        if inDtype != .float32 {
            return (scale.asType(.float32) * xNormed).asType(inDtype)
        }
        return scale * xNormed
    }
}

/// Sinusoidal / cosinusoidal positional encoding.
final class FourierEmbed: Module {
    let dimPos: Int
    let includeInput: Bool
    let numFreqs: Int
    let dimOut: Int
    @ParameterInfo(key: "freq_bands") var freqBands: MLXArray

    init(dimPos: Int, includeInput: Bool, minFreqLog2: Float, maxFreqLog2: Float, numFreqs: Int, logSampling: Bool) {
        self.dimPos = dimPos
        self.includeInput = includeInput
        self.numFreqs = numFreqs
        self.dimOut = (includeInput ? dimPos : 0) + dimPos * numFreqs * 2
        if logSampling {
            let exps = linspace(minFreqLog2, maxFreqLog2, count: numFreqs)
            self._freqBands.wrappedValue = pow(MLXArray(Float(2.0)), exps)
        } else {
            self._freqBands.wrappedValue = linspace(pow(Float(2.0), minFreqLog2), pow(Float(2.0), maxFreqLog2), count: numFreqs)
        }
    }

    func callAsFunction(_ pos: MLXArray) -> MLXArray {
        var out: [MLXArray] = []
        if includeInput { out.append(pos) }
        let posExpanded = pos.expandedDimensions(axis: -1) * freqBands  // (*, dim_pos, nf)
        let batchShape = Array(posExpanded.shape.dropLast(2))
        let flatDim = dimPos * numFreqs
        out.append(sin(posExpanded).reshaped(batchShape + [flatDim]))
        out.append(cos(posExpanded).reshaped(batchShape + [flatDim]))
        return concatenated(out, axis: -1)
    }
}

/// Multihead self attention with optional RMSNorm on q and k.
final class SelfAttentionLayer: Module {
    let dimIn: Int
    let dimQKV: Int
    let numHeads: Int
    let useRMSNorm: Bool
    let dimHead: Int

    @ModuleInfo(key: "linear_qkv") var linearQKV: Linear
    @ModuleInfo(key: "linear_out") var linearOut: Linear
    @ModuleInfo(key: "rmsnorm_q") var rmsnormQ: LitoRMSNorm?
    @ModuleInfo(key: "rmsnorm_k") var rmsnormK: LitoRMSNorm?

    init(dimIn: Int, dimQKV: Int, numHeads: Int = 4, useRMSNorm: Bool = true, addBias: Bool = true) {
        precondition(dimQKV % numHeads == 0, "\(dimQKV), \(numHeads)")
        self.dimIn = dimIn
        self.dimQKV = dimQKV
        self.numHeads = numHeads
        self.useRMSNorm = useRMSNorm
        self.dimHead = dimQKV / numHeads
        self._linearQKV.wrappedValue = Linear(dimIn, 3 * dimQKV, bias: addBias)
        self._linearOut.wrappedValue = Linear(dimQKV, dimIn, bias: addBias)
        if useRMSNorm {
            self._rmsnormQ.wrappedValue = LitoRMSNorm(dimQKV)
            self._rmsnormK.wrappedValue = LitoRMSNorm(dimQKV)
        } else {
            self._rmsnormQ.wrappedValue = nil
            self._rmsnormK.wrappedValue = nil
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (b, n) = (x.shape[0], x.shape[1])
        let qkv = linearQKV(x)
        var parts = split(qkv, parts: 3, axis: -1)
        var q = parts[0], k = parts[1], v = parts[2]
        if useRMSNorm {
            q = rmsnormQ!(q)
            k = rmsnormK!(k)
        }
        q = q.reshaped(b, n, numHeads, dimHead).transposed(0, 2, 1, 3)
        k = k.reshaped(b, n, numHeads, dimHead).transposed(0, 2, 1, 3)
        v = v.reshaped(b, n, numHeads, dimHead).transposed(0, 2, 1, 3)
        var out = scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: Float(pow(Double(dimHead), -0.5)), mask: nil)
        out = out.transposed(0, 2, 1, 3).reshaped(b, n, dimQKV)
        return linearOut(out)
    }
}

/// Multihead cross attention with pre-layer-norm.
final class CrossAttentionLayer: Module {
    let dimQ: Int
    let dimKV: Int
    let dimQKV: Int
    let numHeads: Int
    let useRMSNorm: Bool
    let dimHead: Int

    @ModuleInfo(key: "linear_q") var linearQ: Linear
    @ModuleInfo(key: "linear_kv") var linearKV: Linear
    @ModuleInfo(key: "linear_out") var linearOut: Linear
    @ModuleInfo(key: "rmsnorm_q") var rmsnormQ: LitoRMSNorm?
    @ModuleInfo(key: "rmsnorm_k") var rmsnormK: LitoRMSNorm?
    @ModuleInfo(key: "layernorm_q") var layernormQ: LayerNorm
    @ModuleInfo(key: "layernorm_kv") var layernormKV: LayerNorm

    init(dimQ: Int, dimKV: Int, dimQKV: Int, numHeads: Int = 4, useRMSNorm: Bool = true, addBias: Bool = true) {
        precondition(dimQKV % numHeads == 0)
        self.dimQ = dimQ
        self.dimKV = dimKV
        self.dimQKV = dimQKV
        self.numHeads = numHeads
        self.useRMSNorm = useRMSNorm
        self.dimHead = dimQKV / numHeads
        self._linearQ.wrappedValue = Linear(dimQ, dimQKV, bias: addBias)
        self._linearKV.wrappedValue = Linear(dimKV, 2 * dimQKV, bias: addBias)
        self._linearOut.wrappedValue = Linear(dimQKV, dimQ, bias: addBias)
        if useRMSNorm {
            self._rmsnormQ.wrappedValue = LitoRMSNorm(dimQKV)
            self._rmsnormK.wrappedValue = LitoRMSNorm(dimQKV)
        } else {
            self._rmsnormQ.wrappedValue = nil
            self._rmsnormK.wrappedValue = nil
        }
        self._layernormQ.wrappedValue = LayerNorm(dimensions: dimQ)
        self._layernormKV.wrappedValue = LayerNorm(dimensions: dimKV)
    }

    func callAsFunction(_ query: MLXArray, keyValue: MLXArray) -> MLXArray {
        let (b, n) = (query.shape[0], query.shape[1])
        let m = keyValue.shape[1]
        var q = linearQ(layernormQ(query))
        let kv = linearKV(layernormKV(keyValue))
        let kvParts = split(kv, parts: 2, axis: -1)
        var k = kvParts[0], v = kvParts[1]
        if useRMSNorm {
            q = rmsnormQ!(q)
            k = rmsnormK!(k)
        }
        q = q.reshaped(b, n, numHeads, dimHead).transposed(0, 2, 1, 3)
        k = k.reshaped(b, m, numHeads, dimHead).transposed(0, 2, 1, 3)
        v = v.reshaped(b, m, numHeads, dimHead).transposed(0, 2, 1, 3)
        var out = scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: Float(pow(Double(dimHead), -0.5)), mask: nil)
        out = out.transposed(0, 2, 1, 3).reshaped(b, n, dimQKV)
        return linearOut(out)
    }
}

/// Final projection layer with optional adaLN modulation (dimCondFeature == 0 -> plain LayerNorm).
final class FinalLayer: Module {
    let dimInput: Int
    let dimOutput: Int
    let dimCondFeature: Int

    @ModuleInfo(key: "norm_final") var normFinal: LayerNorm
    @ModuleInfo(key: "linear") var linear: Linear
    @ModuleInfo(key: "adaLN_linear1") var adaLNLinear1: Linear?
    @ModuleInfo(key: "adaLN_linear2") var adaLNLinear2: Linear?

    init(dimInput: Int, dimOutput: Int, dimCondFeature: Int = 0, eps: Float = 1e-6) {
        self.dimInput = dimInput
        self.dimOutput = dimOutput
        self.dimCondFeature = dimCondFeature
        self._normFinal.wrappedValue = LayerNorm(dimensions: dimInput, eps: eps, affine: dimCondFeature == 0)
        self._linear.wrappedValue = Linear(dimInput, dimOutput, bias: true)
        if dimCondFeature > 0 {
            self._adaLNLinear1.wrappedValue = Linear(dimCondFeature, dimCondFeature, bias: true)
            self._adaLNLinear2.wrappedValue = Linear(dimCondFeature, 2 * dimInput, bias: true)
        } else {
            self._adaLNLinear1.wrappedValue = nil
            self._adaLNLinear2.wrappedValue = nil
        }
    }

    func callAsFunction(_ x: MLXArray, condFeature: MLXArray? = nil) -> MLXArray {
        var h = x
        if let cf = condFeature {
            var ada = silu(adaLNLinear1!(cf))
            ada = adaLNLinear2!(ada)
            let parts = split(ada, parts: 2, axis: 1)
            h = modulate(normFinal(h), shift: parts[0], scale: parts[1])
        } else {
            h = normFinal(h)
        }
        return linear(h)
    }
}

/// Two-layer MLP with GELU-tanh activation.
final class Mlp: Module {
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear
    let computeDtype: DType?

    init(inFeatures: Int, hiddenFeatures: Int, outFeatures: Int, computeDtype: DType? = nil) {
        self._fc1.wrappedValue = Linear(inFeatures, hiddenFeatures)
        self._fc2.wrappedValue = Linear(hiddenFeatures, outFeatures)
        self.computeDtype = computeDtype
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let inDtype = x.dtype
        var h = x
        if let cd = computeDtype, inDtype != cd { h = h.asType(cd) }
        h = geluTanh(fc1(h))
        h = fc2(h)
        if let cd = computeDtype, inDtype != cd { h = h.asType(inDtype) }
        return h
    }
}

/// Two-layer MLP with exact (erf-based) GELU.
final class MlpExactGelu: Module {
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear
    let computeDtype: DType?

    init(inFeatures: Int, hiddenFeatures: Int, outFeatures: Int, computeDtype: DType? = nil) {
        self._fc1.wrappedValue = Linear(inFeatures, hiddenFeatures)
        self._fc2.wrappedValue = Linear(hiddenFeatures, outFeatures)
        self.computeDtype = computeDtype
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let inDtype = x.dtype
        var h = x
        if let cd = computeDtype, inDtype != cd { h = h.asType(cd) }
        h = gelu(fc1(h))
        h = fc2(h)
        if let cd = computeDtype, inDtype != cd { h = h.asType(inDtype) }
        return h
    }
}

/// Per-channel learnable scaling vector `gamma`.
final class LayerScale: Module {
    @ParameterInfo(key: "gamma") var gamma: MLXArray

    init(dim: Int, initValue: Float = 1e-5) {
        self._gamma.wrappedValue = MLXArray.full([dim], values: MLXArray(initValue))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        gamma * x
    }
}

/// SwiGLU feed-forward network.
final class SwiGLUFeedForward: Module {
    @ModuleInfo var w1: Linear
    @ModuleInfo var w2: Linear
    @ModuleInfo var w3: Linear
    let computeDtype: DType?

    init(dim: Int, hiddenDim: Int, multipleOf: Int = 256, computeDtype: DType? = nil) {
        var hd = Int(2 * hiddenDim / 3)
        hd = multipleOf * ((hd + multipleOf - 1) / multipleOf)
        self._w1.wrappedValue = Linear(dim, hd, bias: false)
        self._w2.wrappedValue = Linear(hd, dim, bias: true)
        self._w3.wrappedValue = Linear(dim, hd, bias: false)
        self.computeDtype = computeDtype
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let inDtype = x.dtype
        var h = x
        if let cd = computeDtype, inDtype != cd { h = h.asType(cd) }
        var out = w2(silu(w1(h)) * w3(h))
        if let cd = computeDtype, inDtype != cd { out = out.asType(inDtype) }
        return out
    }
}

/// Sinusoidal timestep embedder + 2-layer MLP.
final class SinusoidalEmbedder: Module {
    let hiddenSize: Int
    let frequencyEmbeddingSize: Int
    let maxPeriod: Float
    let dimOut: Int

    @ParameterInfo(key: "freqs") var freqs: MLXArray
    @ModuleInfo(key: "mlp_linear1") var mlpLinear1: Linear
    @ModuleInfo(key: "mlp_linear2") var mlpLinear2: Linear

    init(hiddenSize: Int, frequencyEmbeddingSize: Int = 256, maxPeriod: Float = 10000.0) {
        self.hiddenSize = hiddenSize
        self.frequencyEmbeddingSize = frequencyEmbeddingSize
        self.maxPeriod = maxPeriod
        self.dimOut = hiddenSize
        let half = frequencyEmbeddingSize / 2
        let idx = MLXArray((0..<half).map { Float($0) })
        self._freqs.wrappedValue = exp(-log(maxPeriod) * idx / Float(half))
        self._mlpLinear1.wrappedValue = Linear(frequencyEmbeddingSize, hiddenSize, bias: true)
        self._mlpLinear2.wrappedValue = Linear(hiddenSize, hiddenSize, bias: true)
    }

    func sinusoidalEmbedding(_ t: MLXArray) -> MLXArray {
        let args = t.asType(.float32).expandedDimensions(axis: -1) * freqs.asType(.float32).expandedDimensions(axis: 0)
        var embedding = concatenated([cos(args), sin(args)], axis: -1)
        if frequencyEmbeddingSize % 2 != 0 {
            let b = embedding.shape[0]
            embedding = concatenated([embedding, zeros([b, 1], dtype: embedding.dtype)], axis: -1)
        }
        return embedding
    }

    func callAsFunction(_ t: MLXArray) -> MLXArray {
        var tt = t
        if tt.ndim == 2 { tt = tt.squeezed(axis: -1) }
        var tFreq = sinusoidalEmbedding(tt)
        tFreq = tFreq.asType(mlpLinear1.weight.dtype)
        tFreq = mlpLinear1(tFreq)
        tFreq = silu(tFreq)
        return mlpLinear2(tFreq)
    }
}

/// Final projection: RMSNorm + Linear, no conditioning input.
final class FinalLayerWithRMSNorm: Module {
    let dimInput: Int
    let dimOutput: Int
    @ModuleInfo var norm: LitoRMSNorm
    @ModuleInfo var linear: Linear

    init(dimInput: Int, dimOutput: Int, eps: Float = 1e-6) {
        self.dimInput = dimInput
        self.dimOutput = dimOutput
        self._norm.wrappedValue = LitoRMSNorm(dimInput, eps: eps)
        self._linear.wrappedValue = Linear(dimInput, dimOutput, bias: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear(norm(x))
    }
}
