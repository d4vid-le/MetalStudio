import Foundation
import MLX
import MLXNN

// Port of `src/lito/models/point_decoder.py` SSLatentDecoder + VectorDecoder (torch)
// and TRELLIS `SparseStructureDecoder` (third_party/TRELLIS/trellis/models/sparse_structure_vae.py).

public struct VoxelDecoderConfig: Codable, Sendable {
    public var numBlocks: Int = 4
    public var dimLatent: Int = 32
    public var resSsLatent: Int = 16
    public var dimSsLatent: Int = 8
    public var dimPerceiver: Int = 512
    public var dimQkv: Int = 1024
    public var numSelfAttn: Int = 2
    public var numSelfHeads: Int = 8
    public var numCrossHeads: Int = 8
    public var useRmsnorm: Bool = true
    public var mlpRatio: Float = 4
    public var dimInputLinear: Int = 512
}

// MARK: - VectorDecoder (voxel token -> 16^3 x 8 latent)

final class VoxelPerceiverBlock: Module {
    @ModuleInfo(key: "ca_ln") var caLN: LayerNorm
    @ModuleInfo(key: "ca_layer") var caLayer: MLXSPointCrossAttentionLayer
    @ModuleInfo(key: "ca_mlp") var caMlp: Mlp
    @ModuleInfo(key: "ln1_layers") var ln1Layers: [LayerNorm]
    @ModuleInfo(key: "ln2_layers") var ln2Layers: [LayerNorm]
    @ModuleInfo(key: "sa_layers") var saLayers: [MLXSPointSelfAttentionLayer]
    @ModuleInfo(key: "mlp_layers") var mlpLayers: [Mlp]

    init(_ cfg: VoxelDecoderConfig) {
        let d = cfg.dimPerceiver
        let hidden = Int(Float(d) * cfg.mlpRatio)
        self._caLN.wrappedValue = LayerNorm(dimensions: d, eps: 1e-6)
        self._caLayer.wrappedValue = MLXSPointCrossAttentionLayer(
            dimQ: d, dimKV: d, dimQKV: cfg.dimQkv, numHeads: cfg.numCrossHeads,
            useRmsNorm: cfg.useRmsnorm, addBias: true)
        self._caMlp.wrappedValue = Mlp(inFeatures: d, hiddenFeatures: hidden, outFeatures: d)
        self._ln1Layers.wrappedValue = (0..<cfg.numSelfAttn).map { _ in LayerNorm(dimensions: d, eps: 1e-6) }
        self._ln2Layers.wrappedValue = (0..<cfg.numSelfAttn).map { _ in LayerNorm(dimensions: d, eps: 1e-6) }
        self._saLayers.wrappedValue = (0..<cfg.numSelfAttn).map { _ in
            MLXSPointSelfAttentionLayer(
                dimIn: d, dimQKV: cfg.dimQkv, selfAttnType: "global", numHeads: cfg.numSelfHeads,
                useRmsNorm: cfg.useRmsnorm, addBias: true)
        }
        self._mlpLayers.wrappedValue = (0..<cfg.numSelfAttn).map { _ in
            Mlp(inFeatures: d, hiddenFeatures: hidden, outFeatures: d)
        }
        super.init()
    }

    func callAsFunction(_ q0: MLXArray, keyValue kv0: MLXArray,
                        qSeqLens: [Int], kvSeqLens: [Int]) -> MLXArray {
        var q = q0 + caLayer(q0, keyValue: kv0, qSeqLens: qSeqLens, kvSeqLens: kvSeqLens)
        q = q + caMlp(caLN(q))
        for i in 0..<saLayers.count {
            q = q + saLayers[i](ln1Layers[i](q), seqLens: qSeqLens, voxelInfo: nil)
            q = q + mlpLayers[i](ln2Layers[i](q))
        }
        return q
    }
}

final class VoxelPerceiverEncoder: Module {
    @ModuleInfo(key: "blocks") var blocks: [VoxelPerceiverBlock]

    init(_ cfg: VoxelDecoderConfig) {
        self._blocks.wrappedValue = (0..<cfg.numBlocks).map { _ in VoxelPerceiverBlock(cfg) }
        super.init()
    }

    func callAsFunction(inputTokens: MLXArray, latentTokens: MLXArray,
                        qSeqLens: [Int], kvSeqLens: [Int]) -> MLXArray {
        var latent = latentTokens
        for block in blocks {
            latent = block(latent, keyValue: inputTokens, qSeqLens: qSeqLens, kvSeqLens: kvSeqLens)
        }
        return latent
    }
}

final class MLXVectorDecoder: Module {
    let cfg: VoxelDecoderConfig
    @ModuleInfo(key: "zyx_pos_encoder") var zyxPosEncoder: FourierEmbed
    @ModuleInfo(key: "init_query_linear") var initQueryLinear: Linear
    @ParameterInfo(key: "init_query") var initQuery: MLXArray
    @ModuleInfo(key: "encoder") var encoder: VoxelPerceiverEncoder

    init(_ cfg: VoxelDecoderConfig) {
        self.cfg = cfg
        let r = cfg.resSsLatent
        let numFreqs = cfg.dimPerceiver / 4
        let maxFreqLog2 = Float(log2(Double(r))) + 1
        let posDim = 3 + 3 * numFreqs * 2
        self._zyxPosEncoder.wrappedValue = FourierEmbed(
            dimPos: 3, includeInput: true, minFreqLog2: 0, maxFreqLog2: maxFreqLog2,
            numFreqs: numFreqs, logSampling: true)
        self._initQueryLinear.wrappedValue = Linear(posDim, cfg.dimPerceiver)
        self._initQuery.wrappedValue = zeros([r, r, r, cfg.dimPerceiver])
        self._encoder.wrappedValue = VoxelPerceiverEncoder(cfg)
        super.init()
    }

    /// - Parameter inputTokens: (b, m, dimPerceiver)
    /// - Returns: (b, r^3, dimPerceiver)
    func callAsFunction(_ inputTokens: MLXArray) -> MLXArray {
        let r = cfg.resSsLatent
        let vals = (0..<r).map { (Float($0) + 0.5) * (2.0 / Float(r)) - 1.0 }
        var pos = [Float]()
        pos.reserveCapacity(r * r * r * 3)
        for i in 0..<r {
            for j in 0..<r {
                for k in 0..<r {
                    pos.append(vals[i]); pos.append(vals[j]); pos.append(vals[k])
                }
            }
        }
        let posArr = MLXArray(pos).reshaped(r, r, r, 3)
        let pose = zyxPosEncoder(posArr)  // (r,r,r,posDim)
        let latents = initQuery + initQueryLinear(pose)  // (r,r,r,dim)
        let b = inputTokens.shape[0]
        let m = inputTokens.shape[1]
        let qhw = r * r * r
        let out = encoder(
            inputTokens: inputTokens.reshaped(b * m, cfg.dimPerceiver),
            latentTokens: latents.reshaped(b * qhw, cfg.dimPerceiver),
            qSeqLens: Array(repeating: qhw, count: b), kvSeqLens: Array(repeating: m, count: b))
        return out.reshaped(b, qhw, cfg.dimPerceiver)
    }
}

/// SSLatentDecoder: shape tokens (b, 8192, 32) -> sparse-structure latent (b, 8, 16, 16, 16).
final class SSLatentDecoder: Module {
    let cfg: VoxelDecoderConfig
    @ModuleInfo(key: "input_linear") var inputLinear: Linear
    @ModuleInfo(key: "net") var net: MLXVectorDecoder
    @ModuleInfo(key: "final_layer") var finalLayer: FinalLayer

    init(_ cfg: VoxelDecoderConfig) {
        self.cfg = cfg
        self._inputLinear.wrappedValue = Linear(cfg.dimLatent, cfg.dimInputLinear)
        self._net.wrappedValue = MLXVectorDecoder(cfg)
        self._finalLayer.wrappedValue = FinalLayer(dimInput: cfg.dimPerceiver, dimOutput: cfg.dimSsLatent, dimCondFeature: 0)
        super.init()
    }

    func callAsFunction(_ latentTokens: MLXArray) -> MLXArray {
        let x = inputLinear(latentTokens)
        var out = net(x)  // (b, r^3, dimPerceiver)
        out = finalLayer(out)  // (b, r^3, dimSsLatent)
        let b = latentTokens.shape[0]
        let r = cfg.resSsLatent
        return out.reshaped(b, r, r, r, cfg.dimSsLatent).transposed(0, 4, 1, 2, 3)
    }
}

// MARK: - TRELLIS SparseStructureDecoder (NCDHW conv3d stack)

/// LayerNorm over the channel dim (dim=1) of an NCDHW tensor, computed in fp32 (TRELLIS ChannelLayerNorm32).
final class ChannelLayerNorm: Module {
    let eps: Float
    @ParameterInfo var weight: MLXArray
    @ParameterInfo var bias: MLXArray

    init(_ dim: Int, eps: Float = 1e-5) {
        self.eps = eps
        self._weight.wrappedValue = ones([dim])
        self._bias.wrappedValue = zeros([dim])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let inDtype = x.dtype
        let xf = x.asType(.float32)
        let t = xf.transposed(0, 2, 3, 4, 1)  // (b,d,h,w,c)
        let mean = t.mean(axis: -1, keepDims: true)
        let centered = t - mean
        let v = (centered * centered).mean(axis: -1, keepDims: true)
        let y = centered * rsqrt(v + eps) * weight + bias
        return y.transposed(0, 4, 1, 2, 3).asType(inDtype)
    }
}

/// 3D convolution with PyTorch layout: NCDHW activations, weight (O, I, kD, kH, kW).
final class Conv3dNCDHW: Module {
    let padding: IntOrTriple
    @ParameterInfo var weight: MLXArray
    @ParameterInfo var bias: MLXArray?

    init(inChannels: Int, outChannels: Int, kernelSize: Int, padding: Int, bias: Bool = true) {
        self.padding = IntOrTriple(padding)
        self._weight.wrappedValue = zeros([outChannels, inChannels, kernelSize, kernelSize, kernelSize])
        self._bias.wrappedValue = bias ? zeros([outChannels]) : nil
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let w = weight.transposed(0, 2, 3, 4, 1)  // (O, kD, kH, kW, I)
        let xh = x.transposed(0, 2, 3, 4, 1)  // NDHWC
        var y = conv3d(xh, w, stride: 1, padding: padding, dilation: 1, groups: 1)
        if let b = bias { y = y + b }
        return y.transposed(0, 4, 1, 2, 3)  // NCDHW
    }
}

final class SSResBlock3d: Module, UnaryLayer {
    @ModuleInfo(key: "norm1") var norm1: ChannelLayerNorm
    @ModuleInfo(key: "norm2") var norm2: ChannelLayerNorm
    @ModuleInfo(key: "conv1") var conv1: Conv3dNCDHW
    @ModuleInfo(key: "conv2") var conv2: Conv3dNCDHW

    init(channels: Int) {
        self._norm1.wrappedValue = ChannelLayerNorm(channels)
        self._norm2.wrappedValue = ChannelLayerNorm(channels)
        self._conv1.wrappedValue = Conv3dNCDHW(inChannels: channels, outChannels: channels, kernelSize: 3, padding: 1)
        self._conv2.wrappedValue = Conv3dNCDHW(inChannels: channels, outChannels: channels, kernelSize: 3, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = conv1(silu(norm1(x)))
        h = conv2(silu(norm2(h)))
        return h + x
    }
}

final class SSUpsampleBlock3d: Module, UnaryLayer {
    let outChannels: Int
    @ModuleInfo(key: "conv") var conv: Conv3dNCDHW

    init(inChannels: Int, outChannels: Int) {
        self.outChannels = outChannels
        self._conv.wrappedValue = Conv3dNCDHW(inChannels: inChannels, outChannels: outChannels * 8, kernelSize: 3, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = conv(x)
        let b = y.shape[0]
        let c = y.shape[1] / 8
        let d = y.shape[2], h = y.shape[3], w = y.shape[4]
        // pixel_shuffle_3d(2): reshape(b, C, 2,2,2, D,H,W) -> permute(0,1,5,2,6,3,7,4) -> reshape(b, C, 2D,2H,2W)
        return y.reshaped(b, c, 2, 2, 2, d, h, w)
            .transposed(0, 1, 5, 2, 6, 3, 7, 4)
            .reshaped(b, c, d * 2, h * 2, w * 2)
    }
}

final class SSOutLayer: Module {
    @ModuleInfo(key: "norm") var norm: ChannelLayerNorm
    @ModuleInfo(key: "conv") var conv: Conv3dNCDHW

    init(channels: Int, outChannels: Int) {
        self._norm.wrappedValue = ChannelLayerNorm(channels)
        self._conv.wrappedValue = Conv3dNCDHW(inChannels: channels, outChannels: outChannels, kernelSize: 3, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        conv(silu(norm(x)))
    }
}

/// TRELLIS sparse-structure decoder: (b, 8, 16, 16, 16) -> logits (b, 1, 64, 64, 64).
final class SparseStructureDecoder: Module {
    let latentChannels: Int
    let outChannels: Int
    let channels: [Int]

    @ModuleInfo(key: "input_layer") var inputLayer: Conv3dNCDHW
    @ModuleInfo(key: "middle_block") var middleBlock: [SSResBlock3d]
    @ModuleInfo(key: "blocks") var blocks: [UnaryLayer]
    @ModuleInfo(key: "out_layer") var outLayer: SSOutLayer

    init(latentChannels: Int = 8, outChannels: Int = 1, channels: [Int] = [512, 128, 32],
         numResBlocks: Int = 2, numResBlocksMiddle: Int = 2) {
        self.latentChannels = latentChannels
        self.outChannels = outChannels
        self.channels = channels
        self._inputLayer.wrappedValue = Conv3dNCDHW(inChannels: latentChannels, outChannels: channels[0], kernelSize: 3, padding: 1)
        self._middleBlock.wrappedValue = (0..<numResBlocksMiddle).map { _ in SSResBlock3d(channels: channels[0]) }
        var blk: [UnaryLayer] = []
        for (i, ch) in channels.enumerated() {
            for _ in 0..<numResBlocks { blk.append(SSResBlock3d(channels: ch)) }
            if i < channels.count - 1 {
                blk.append(SSUpsampleBlock3d(inChannels: ch, outChannels: channels[i + 1]))
            }
        }
        self._blocks.wrappedValue = blk
        self._outLayer.wrappedValue = SSOutLayer(channels: channels.last!, outChannels: outChannels)
        super.init()
    }

    func callAsFunction(_ x0: MLXArray) -> MLXArray {
        var x = inputLayer(x0)
        for b in middleBlock { x = b(x) }
        for b in blocks { x = b(x) }
        return outLayer(x)
    }
}
