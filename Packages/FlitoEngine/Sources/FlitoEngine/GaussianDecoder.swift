import Foundation
import MLX
import MLXNN

// Port of `src/lito/mlx/models/gaussian_decoder.py` — GaussianDecoderXv + perceiver stack.

public struct VoxelInfo {
    public var forwardIdxs: MLXArray
    public var backwardIdxs: MLXArray
    public var cuSeqLens: [MLXArray]
    public var maxSeqLens: [Int]
    public var chunkStartIdxs: [Int]
}

// MARK: - Packed <-> batched helpers

func packedToBatched(_ packed: MLXArray, seqLens: [Int]) -> (batched: MLXArray, mask: MLXArray) {
    let b = seqLens.count
    if b == 1 {
        let n = packed.shape[0]
        return (packed.expandedDimensions(axis: 0), ones([1, n], dtype: .bool))
    }
    let maxLen = seqLens.max()!
    let trailing = Array(packed.shape.dropFirst())
    var rows: [MLXArray] = []
    var masks: [MLXArray] = []
    var offset = 0
    for sl in seqLens {
        let slice = packed[offset..<(offset + sl)]
        let pad = zeros([maxLen - sl] + trailing, dtype: packed.dtype)
        rows.append(concatenated([slice, pad], axis: 0))
        masks.append(concatenated([ones([sl], dtype: .bool), zeros([maxLen - sl], dtype: .bool)], axis: 0))
        offset += sl
    }
    return (stacked(rows, axis: 0), stacked(masks, axis: 0))
}

func batchedToPacked(_ batched: MLXArray, seqLens: [Int]) -> MLXArray {
    if seqLens.count == 1 {
        return batched.squeezed(axis: 0)
    }
    var parts: [MLXArray] = []
    for (i, sl) in seqLens.enumerated() {
        parts.append(batched[i, 0..<sl])
    }
    return concatenated(parts, axis: 0)
}

// MARK: - SwiGLU (xformers-style: w3(silu(w1(x)) * w2(x)))

final class MLXSwiGLU: Module {
    @ModuleInfo var w1: Linear
    @ModuleInfo var w2: Linear
    @ModuleInfo var w3: Linear

    init(inFeatures: Int, hiddenFeatures: Int, outFeatures: Int? = nil, bias: Bool = true) {
        let out = outFeatures ?? inFeatures
        self._w1.wrappedValue = Linear(inFeatures, hiddenFeatures, bias: bias)
        self._w2.wrappedValue = Linear(inFeatures, hiddenFeatures, bias: bias)
        self._w3.wrappedValue = Linear(hiddenFeatures, out, bias: bias)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w3(silu(w1(x)) * w2(x))
    }
}

// MARK: - Cross attention (global, packed)

final class MLXSPointCrossAttentionLayer: Module {
    let dimQ: Int
    let dimKV: Int
    let dimQKV: Int
    let numHeads: Int
    let useRmsNorm: Bool
    let dimHead: Int

    @ModuleInfo(key: "layernorm_q") var layernormQ: LayerNorm
    @ModuleInfo(key: "layernorm_kv") var layernormKV: LayerNorm
    @ModuleInfo(key: "linear_q") var linearQ: Linear
    @ModuleInfo(key: "linear_kv") var linearKV: Linear
    @ModuleInfo(key: "linear_out") var linearOut: Linear
    @ModuleInfo(key: "rmsnorm_q") var rmsnormQ: LitoRMSNorm?
    @ModuleInfo(key: "rmsnorm_k") var rmsnormK: LitoRMSNorm?

    init(dimQ: Int, dimKV: Int, dimQKV: Int, numHeads: Int = 8, useRmsNorm: Bool = true, addBias: Bool = true) {
        precondition(dimQKV % numHeads == 0)
        self.dimQ = dimQ
        self.dimKV = dimKV
        self.dimQKV = dimQKV
        self.numHeads = numHeads
        self.useRmsNorm = useRmsNorm
        self.dimHead = dimQKV / numHeads
        self._layernormQ.wrappedValue = LayerNorm(dimensions: dimQ)
        self._layernormKV.wrappedValue = LayerNorm(dimensions: dimKV)
        self._linearQ.wrappedValue = Linear(dimQ, dimQKV, bias: addBias)
        self._linearKV.wrappedValue = Linear(dimKV, 2 * dimQKV, bias: addBias)
        self._linearOut.wrappedValue = Linear(dimQKV, dimQ, bias: addBias)
        if useRmsNorm {
            self._rmsnormQ.wrappedValue = LitoRMSNorm(dimQKV)
            self._rmsnormK.wrappedValue = LitoRMSNorm(dimQKV)
        } else {
            self._rmsnormQ.wrappedValue = nil
            self._rmsnormK.wrappedValue = nil
        }
        super.init()
    }

    func callAsFunction(_ query0: MLXArray, keyValue keyValue0: MLXArray,
                        qSeqLens: [Int], kvSeqLens: [Int]) -> MLXArray {
        let bn = query0.shape[0]
        var query = linearQ(layernormQ(query0))
        let kv = linearKV(layernormKV(keyValue0))
        let parts = split(kv, parts: 2, axis: -1)
        var key = parts[0], value = parts[1]
        if useRmsNorm {
            query = rmsnormQ!(query)
            key = rmsnormK!(key)
        }
        query = query.reshaped(bn, numHeads, dimHead)
        let bm = key.shape[0]
        key = key.reshaped(bm, numHeads, dimHead)
        value = value.reshaped(bm, numHeads, dimHead)

        var (qB, _) = packedToBatched(query, seqLens: qSeqLens)
        let (kB, kvMask) = packedToBatched(key, seqLens: kvSeqLens)
        let (vB, _) = packedToBatched(value, seqLens: kvSeqLens)
        qB = qB.transposed(0, 2, 1, 3)
        let kBt = kB.transposed(0, 2, 1, 3)
        let vBt = vB.transposed(0, 2, 1, 3)
        let kvMaskSDPA = kvMask.expandedDimensions(axis: 1).expandedDimensions(axis: 1)  // (b,1,1,max_kv)
        var out = scaledDotProductAttention(
            queries: qB, keys: kBt, values: vBt,
            scale: Float(pow(Double(dimHead), -0.5)), mask: kvMaskSDPA)
        out = out.transposed(0, 2, 1, 3)
        out = out.reshaped(out.shape[0], out.shape[1], dimQKV)
        out = batchedToPacked(out, seqLens: qSeqLens)
        return linearOut(out)
    }
}

// MARK: - Self attention (global / localized voxel)

final class MLXSPointSelfAttentionLayer: Module {
    let dimIn: Int
    let dimQKV: Int
    let selfAttnType: String
    let numHeads: Int
    let useRmsNorm: Bool
    let dimHead: Int

    @ModuleInfo(key: "linear_qkv") var linearQKV: Linear
    @ModuleInfo(key: "linear_out") var linearOut: Linear
    @ModuleInfo(key: "rmsnorm_q") var rmsnormQ: LitoRMSNorm?
    @ModuleInfo(key: "rmsnorm_k") var rmsnormK: LitoRMSNorm?

    init(dimIn: Int, dimQKV: Int, selfAttnType: String, numHeads: Int = 8,
         useRmsNorm: Bool = true, addBias: Bool = true) {
        precondition(dimQKV % numHeads == 0)
        self.dimIn = dimIn
        self.dimQKV = dimQKV
        self.selfAttnType = selfAttnType
        self.numHeads = numHeads
        self.useRmsNorm = useRmsNorm
        self.dimHead = dimQKV / numHeads
        self._linearQKV.wrappedValue = Linear(dimIn, 3 * dimQKV, bias: addBias)
        self._linearOut.wrappedValue = Linear(dimQKV, dimIn, bias: addBias)
        if useRmsNorm {
            self._rmsnormQ.wrappedValue = LitoRMSNorm(dimQKV)
            self._rmsnormK.wrappedValue = LitoRMSNorm(dimQKV)
        } else {
            self._rmsnormQ.wrappedValue = nil
            self._rmsnormK.wrappedValue = nil
        }
        super.init()
    }

    private func globalAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, seqLens: [Int]) -> MLXArray {
        var (qB, mask) = packedToBatched(q, seqLens: seqLens)
        let (kB, _) = packedToBatched(k, seqLens: seqLens)
        let (vB, _) = packedToBatched(v, seqLens: seqLens)
        qB = qB.transposed(0, 2, 1, 3)
        let kBt = kB.transposed(0, 2, 1, 3)
        let vBt = vB.transposed(0, 2, 1, 3)
        mask = mask.expandedDimensions(axis: 1).expandedDimensions(axis: 1)
        var out = scaledDotProductAttention(
            queries: qB, keys: kBt, values: vBt,
            scale: Float(pow(Double(dimHead), -0.5)), mask: mask)
        out = out.transposed(0, 2, 1, 3)
        return batchedToPacked(out, seqLens: seqLens)
    }

    private func voxelAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, voxelInfo: VoxelInfo) -> MLXArray {
        let sortedQ = take(q, voxelInfo.forwardIdxs, axis: 0)
        let sortedK = take(k, voxelInfo.forwardIdxs, axis: 0)
        let sortedV = take(v, voxelInfo.forwardIdxs, axis: 0)
        let h = q.shape[1]
        let dh = q.shape[2]
        let scale = Float(pow(Double(dimHead), -0.5))

        var outChunks: [MLXArray] = []
        for chunkIdx in 0..<voxelInfo.cuSeqLens.count {
            let chunkStart = voxelInfo.chunkStartIdxs[chunkIdx]
            let chunkEnd = voxelInfo.chunkStartIdxs[chunkIdx + 1]
            let chunkQ = sortedQ[chunkStart..<chunkEnd]
            let chunkK = sortedK[chunkStart..<chunkEnd]
            let chunkV = sortedV[chunkStart..<chunkEnd]

            let cuArr = voxelInfo.cuSeqLens[chunkIdx]
            eval(cuArr)
            let cu: [Int32] = cuArr.asArray(Int32.self)
            let maxLen = voxelInfo.maxSeqLens[chunkIdx]
            let numCells = cu.count - 1

            var padIdx = [Int32](repeating: 0, count: numCells * maxLen)
            var validIdx = [Int32]()
            var lens = [Int32](repeating: 0, count: numCells)
            for c in 0..<numCells {
                let start = Int(cu[c])
                let len = Int(cu[c + 1]) - start
                lens[c] = Int32(len)
                for p in 0..<maxLen {
                    padIdx[c * maxLen + p] = p < len ? Int32(start + p) : 0
                }
                for p in 0..<len { validIdx.append(Int32(c * maxLen + p)) }
            }
            let padIdxArr = MLXArray(padIdx)
            let validIdxArr = MLXArray(validIdx)

            var paddedQ = take(chunkQ, padIdxArr, axis: 0).reshaped(numCells, maxLen, h, dh)
            var paddedK = take(chunkK, padIdxArr, axis: 0).reshaped(numCells, maxLen, h, dh)
            var paddedV = take(chunkV, padIdxArr, axis: 0).reshaped(numCells, maxLen, h, dh)
            paddedQ = paddedQ.transposed(0, 2, 1, 3)
            paddedK = paddedK.transposed(0, 2, 1, 3)
            paddedV = paddedV.transposed(0, 2, 1, 3)

            let cellLens = MLXArray(lens)
            var cellMask = arange(0, maxLen).expandedDimensions(axis: 0) .< cellLens.expandedDimensions(axis: -1)
            cellMask = cellMask.expandedDimensions(axis: 1).expandedDimensions(axis: 1)  // (numCells,1,1,maxLen)

            var chunkOut = scaledDotProductAttention(
                queries: paddedQ, keys: paddedK, values: paddedV, scale: scale, mask: cellMask)
            chunkOut = chunkOut.transposed(0, 2, 1, 3).reshaped(numCells * maxLen, h, dh)
            outChunks.append(take(chunkOut, validIdxArr, axis: 0))
        }
        var out = concatenated(outChunks, axis: 0)
        out = take(out, voxelInfo.backwardIdxs, axis: 0)
        return out
    }

    func callAsFunction(_ x: MLXArray, seqLens: [Int], voxelInfo: VoxelInfo? = nil) -> MLXArray {
        let bn = x.shape[0]
        let qkv = linearQKV(x)
        let parts = split(qkv, parts: 3, axis: -1)
        var q = parts[0], k = parts[1], v = parts[2]
        if useRmsNorm {
            q = rmsnormQ!(q)
            k = rmsnormK!(k)
        }
        q = q.reshaped(bn, numHeads, dimHead)
        k = k.reshaped(bn, numHeads, dimHead)
        v = v.reshaped(bn, numHeads, dimHead)
        var out: MLXArray
        switch selfAttnType {
        case "global":
            out = globalAttention(q, k, v, seqLens: seqLens)
        case "localized_voxel":
            precondition(voxelInfo != nil, "voxel_info required for localized_voxel self-attention")
            out = voxelAttention(q, k, v, voxelInfo: voxelInfo!)
        default:
            preconditionFailure("self_attn_type=\(selfAttnType)")
        }
        out = out.reshaped(bn, dimQKV)
        return linearOut(out)
    }
}

// MARK: - Perceiver encoder block + stack

final class MLXSPointPerceiverEncoderBlock: Module {
    let addKvLinear: Bool
    let numSelfAttn: Int

    @ModuleInfo(key: "kv_linear") var kvLinear: Linear?
    @ModuleInfo(key: "ca_layer") var caLayer: MLXSPointCrossAttentionLayer
    @ModuleInfo(key: "ca_ln") var caLN: LayerNorm
    @ModuleInfo(key: "ca_mlp") var caMlp: MLXSwiGLU
    @ModuleInfo(key: "ln1_layers") var ln1Layers: [LayerNorm]
    @ModuleInfo(key: "sa_layers") var saLayers: [MLXSPointSelfAttentionLayer]
    @ModuleInfo(key: "ln2_layers") var ln2Layers: [LayerNorm]
    @ModuleInfo(key: "mlp_layers") var mlpLayers: [MLXSwiGLU]

    init(dimLatent: Int, dimToken: Int, dimQKV: Int, crossAttnType: String, selfAttnType: String,
         numSelfAttn: Int = 2, numSelfHeads: Int = 8, numCrossHeads: Int = 8, useRmsNorm: Bool = true,
         mlpRatio: Float = 4, mlpType: String = "swiglu", linearInAttnAddBias: Bool = false,
         mlpAddBias: Bool = false, addKvLinear: Bool = false) {
        precondition(mlpType == "swiglu", "only SwiGLU MLPs supported here")
        self.addKvLinear = addKvLinear
        self.numSelfAttn = numSelfAttn
        if addKvLinear {
            self._kvLinear.wrappedValue = Linear(dimToken, dimToken, bias: false)
        } else {
            self._kvLinear.wrappedValue = nil
        }
        self._caLayer.wrappedValue = MLXSPointCrossAttentionLayer(
            dimQ: dimLatent, dimKV: dimToken, dimQKV: dimQKV, numHeads: numCrossHeads,
            useRmsNorm: useRmsNorm, addBias: linearInAttnAddBias)
        self._caLN.wrappedValue = LayerNorm(dimensions: dimLatent, eps: 1e-6)
        let mlpHidden = Int(Float(dimLatent) * mlpRatio)
        self._caMlp.wrappedValue = MLXSwiGLU(
            inFeatures: dimLatent, hiddenFeatures: mlpHidden, outFeatures: nil, bias: mlpAddBias)
        self._ln1Layers.wrappedValue = (0..<numSelfAttn).map { _ in LayerNorm(dimensions: dimLatent, eps: 1e-6) }
        self._ln2Layers.wrappedValue = (0..<numSelfAttn).map { _ in LayerNorm(dimensions: dimLatent, eps: 1e-6) }
        self._saLayers.wrappedValue = (0..<numSelfAttn).map { _ in
            MLXSPointSelfAttentionLayer(
                dimIn: dimLatent, dimQKV: dimQKV, selfAttnType: selfAttnType, numHeads: numSelfHeads,
                useRmsNorm: useRmsNorm, addBias: linearInAttnAddBias)
        }
        self._mlpLayers.wrappedValue = (0..<numSelfAttn).map { _ in
            MLXSwiGLU(inFeatures: dimLatent, hiddenFeatures: mlpHidden, outFeatures: nil, bias: mlpAddBias)
        }
        super.init()
    }

    func callAsFunction(_ query0: MLXArray, keyValue keyValue0: MLXArray,
                        qSeqLens: [Int], kvSeqLens: [Int],
                        voxelInfos: [VoxelInfo]? = nil) -> MLXArray {
        var keyValue = keyValue0
        if addKvLinear { keyValue = kvLinear!(keyValue) }
        var query = query0 + caLayer(query0, keyValue: keyValue, qSeqLens: qSeqLens, kvSeqLens: kvSeqLens)
        query = query + caMlp(caLN(query))
        for i in 0..<numSelfAttn {
            let vi: VoxelInfo? = voxelInfos?[i]
            query = query + saLayers[i](ln1Layers[i](query), seqLens: qSeqLens, voxelInfo: vi)
            query = query + mlpLayers[i](ln2Layers[i](query))
        }
        return query
    }
}

final class MLXSPointPerceiverEncoder: Module {
    @ModuleInfo(key: "blocks") var blocks: [MLXSPointPerceiverEncoderBlock]

    init(blocks: [MLXSPointPerceiverEncoderBlock]) {
        self._blocks.wrappedValue = blocks
        super.init()
    }

    func callAsFunction(inputTokens: MLXArray, latentTokens: MLXArray,
                        qSeqLens: [Int], kvSeqLens: [Int],
                        voxelInfosPerBlock: [[VoxelInfo]?]? = nil) -> MLXArray {
        var latent = latentTokens
        for (i, block) in blocks.enumerated() {
            let voxelInfos: [VoxelInfo]? = voxelInfosPerBlock?[i]
            latent = block(latent, keyValue: inputTokens, qSeqLens: qSeqLens, kvSeqLens: kvSeqLens, voxelInfos: voxelInfos)
        }
        return latent
    }
}

// MARK: - Output MLP

final class MLXOutputMLP: Module {
    @ModuleInfo(key: "norms") var norms: [LayerNorm]
    @ModuleInfo(key: "mlps") var mlps: [MLXSwiGLU]
    @ModuleInfo(key: "final_layer") var finalLayer: FinalLayer

    init(numLayers: Int, dimIn: Int, dimHidden: Int, dimOut: Int, mlpType: String = "swiglu",
         mlpAddBias: Bool = true, contract: Bool = false) {
        precondition(mlpType == "swiglu")
        var norms: [LayerNorm] = []
        var mlps: [MLXSwiGLU] = []
        var currentDim = dimIn
        for _ in 0..<numLayers {
            norms.append(LayerNorm(dimensions: currentDim, eps: 1e-6))
            let outFeatures = contract ? dimIn : dimHidden
            mlps.append(MLXSwiGLU(inFeatures: currentDim, hiddenFeatures: dimHidden, outFeatures: outFeatures, bias: mlpAddBias))
            currentDim = outFeatures
        }
        self._norms.wrappedValue = norms
        self._mlps.wrappedValue = mlps
        self._finalLayer.wrappedValue = FinalLayer(dimInput: currentDim, dimOutput: dimOut, dimCondFeature: 0)
        super.init()
    }

    func callAsFunction(_ x0: MLXArray) -> MLXArray {
        var x = x0
        for (norm, mlp) in zip(norms, mlps) {
            x = mlp(norm(x))
        }
        x = finalLayer.normFinal(x)
        x = finalLayer.linear(x)
        return x
    }
}

// MARK: - GaussianDecoderXv

public struct GaussianDecoderConfig: Codable, Sendable {
    public var xyzDimPos: Int = 3
    public var xyzIncludeInput: Bool = false
    public var xyzMinFreqLog2: Float = 0.0
    public var xyzMaxFreqLog2: Float = 12.0
    public var xyzNumFreqs: Int = 32
    public var xyzLogSampling: Bool = true
    public var givenPointInputs: [String] = ["xyz", "xyz_encoded"]
    public var perceiverDim: Int = 512
    public var dimToken: Int = 32
    public var numBlocks: Int = 6
    public var numSelfAttn: Int = 2
    public var numSelfHeads: Int = 8
    public var numCrossHeads: Int = 8
    public var useRmsNorm: Bool = true
    public var addBias: Bool = true
    public var addKvLinear: Bool = true
    public var mlpRatio: Float = 4.0
    public var selfAttnType: String = "localized_voxel"
    public var crossAttnType: String = "global"
    public var selfCellWidths: [Float] = []
    public var gsExpansionRatio: Int = 64
    public var numPointMlpLayers: Int = 1
    public var numShapeMlpLayers: Int = 1
    public var numColorMlpLayers: Int = 1
    public var dimShapeOut: Int = 640
    public var dimColorOut: Int = 3136
    public var regionScaling: Float = 0.05
    public var scalingLogitBias: Float = 0
    public var scalingScalar: Float = 0.01
    public var minScaling: Float = 0.001
    public var opacityLogitBias: Float = 0.1
    public var opacityLogitScale: Float = 1.0
    public var minOpacity: Float = 0
    public var maxOpacity: Float = 1
    public var useUnitOpacity: Bool = false
}

final class MLXGaussianDecoderXv: Module {
    let config: GaussianDecoderConfig
    let gsExpansionRatio: Int
    let givenPointInputs: [String]

    @ModuleInfo(key: "xyz_encoding") var xyzEncoding: FourierEmbed
    @ModuleInfo(key: "point_linear") var pointLinear: Linear
    @ModuleInfo(key: "point_mlp") var pointMlp: MLXOutputMLP?
    @ModuleInfo(key: "perceiver") var perceiver: MLXSPointPerceiverEncoder
    @ModuleInfo(key: "gs_output_shape_mlp") var gsOutputShapeMlp: MLXOutputMLP
    @ModuleInfo(key: "gs_output_color_mlp") var gsOutputColorMlp: MLXOutputMLP

    init(_ config: GaussianDecoderConfig) {
        self.config = config
        self.gsExpansionRatio = config.gsExpansionRatio
        self.givenPointInputs = config.givenPointInputs
        let xyzEnc = FourierEmbed(
            dimPos: config.xyzDimPos, includeInput: config.xyzIncludeInput,
            minFreqLog2: config.xyzMinFreqLog2, maxFreqLog2: config.xyzMaxFreqLog2,
            numFreqs: config.xyzNumFreqs, logSampling: config.xyzLogSampling)
        self._xyzEncoding.wrappedValue = xyzEnc

        var pointLinearDimIn = 0
        for name in config.givenPointInputs {
            if name == "xyz" { pointLinearDimIn += 3 }
            else if name == "xyz_encoded" { pointLinearDimIn += xyzEnc.dimOut }
            else { preconditionFailure("given_point_input=\(name)") }
        }
        self._pointLinear.wrappedValue = Linear(pointLinearDimIn, config.perceiverDim)
        if config.numPointMlpLayers > 0 {
            self._pointMlp.wrappedValue = MLXOutputMLP(
                numLayers: config.numPointMlpLayers, dimIn: config.perceiverDim,
                dimHidden: config.perceiverDim, dimOut: config.perceiverDim, mlpAddBias: false)
        } else {
            self._pointMlp.wrappedValue = nil
        }

        let blocks = (0..<config.numBlocks).map { _ in
            MLXSPointPerceiverEncoderBlock(
                dimLatent: config.perceiverDim, dimToken: config.dimToken, dimQKV: config.perceiverDim,
                crossAttnType: config.crossAttnType, selfAttnType: config.selfAttnType,
                numSelfAttn: config.numSelfAttn, numSelfHeads: config.numSelfHeads,
                numCrossHeads: config.numCrossHeads, useRmsNorm: config.useRmsNorm,
                mlpRatio: config.mlpRatio, mlpType: "swiglu",
                linearInAttnAddBias: config.addBias, mlpAddBias: false, addKvLinear: config.addKvLinear)
        }
        self._perceiver.wrappedValue = MLXSPointPerceiverEncoder(blocks: blocks)
        self._gsOutputShapeMlp.wrappedValue = MLXOutputMLP(
            numLayers: config.numShapeMlpLayers, dimIn: config.perceiverDim,
            dimHidden: config.perceiverDim, dimOut: config.dimShapeOut, mlpAddBias: false)
        self._gsOutputColorMlp.wrappedValue = MLXOutputMLP(
            numLayers: config.numColorMlpLayers, dimIn: config.perceiverDim,
            dimHidden: config.perceiverDim, dimOut: config.dimColorOut, mlpAddBias: false)
        super.init()
    }

    /// - Returns: (shapeOut (bm, dimShapeOut), colorOut (bm, dimColorOut))
    func callAsFunction(latent: MLXArray, initQueryCoord: MLXArray,
                        qSeqLens: [Int], kvSeqLens: [Int],
                        voxelInfosPerBlock: [[VoxelInfo]?]? = nil) -> (shapeOut: MLXArray, colorOut: MLXArray) {
        var parts: [MLXArray] = []
        for name in givenPointInputs {
            if name == "xyz" { parts.append(initQueryCoord) }
            else if name == "xyz_encoded" { parts.append(xyzEncoding(initQueryCoord)) }
            else { preconditionFailure("given_point_input=\(name)") }
        }
        var initQuery = parts.count > 1 ? concatenated(parts, axis: -1) : parts[0]
        initQuery = pointLinear(initQuery)
        if let pm = pointMlp { initQuery = pm(initQuery) }
        let queryLatent = perceiver(
            inputTokens: latent, latentTokens: initQuery, qSeqLens: qSeqLens, kvSeqLens: kvSeqLens,
            voxelInfosPerBlock: voxelInfosPerBlock)
        let shapeOut = gsOutputShapeMlp(queryLatent)
        let colorOut = gsOutputColorMlp(queryLatent)
        return (shapeOut, colorOut)
    }
}
