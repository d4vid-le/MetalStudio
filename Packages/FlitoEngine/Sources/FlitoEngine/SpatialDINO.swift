import Foundation
import MLX
import MLXNN

// Port of `src/lito/mlx/models/spatial_dino.py` — SpatialDinov2 image conditioning encoder.

public struct SpatialDINOConfig: Codable, Sendable {
    public var embedDim: Int = 1024
    public var patchSize: Int = 14
    public var numHeads: Int = 16
    public var numBlocks: Int = 24
    public var numRegisterTokens: Int = 4
    public var mlpRatio: Float = 4.0
    public var targetPh: Int = 37
    public var targetPw: Int = 37
    public var dinoLayerIdxs: [Int] = []
    public var dinoNormalizeTokens: Bool = false
    public var dinoNormalizeConcatTokens: Bool = true
    public var dinoUseCls: Bool = true
    public var dinoUseRegisters: Bool = true
    public var learnableModelType: String = "linear"
    public var learnableInChannels: Int = 4
    public var learnableOutChannels: Int = 1024
    public var learnableInputTypes: [String] = ["rgb", "alpha"]
    public var learnableAddLayerNorm: Bool = false
    public var learnableModelFirstTransformsRgb: Bool = true
    public var learnableAddJointLayernorm: Bool = false
    public var appendPatchCenterPlucker: Bool = false
    public var appendPatchCenterPinhole: Bool = false
    public var numExtraTokens: Int = 5
}

/// SpatialDinov2 inference encoder: DINOv2 multi-layer features + learnable conv branch.
final class MLXSpatialDinov2: Module {
    let config: SpatialDINOConfig

    @ModuleInfo(key: "dinov2_model") var dinov2Model: MLXDinov2
    @ModuleInfo(key: "learnable_model") var learnableModel: Conv2d?
    @ModuleInfo(key: "learnable_linear_layernorm") var learnableLinearLayerNorm: LayerNorm?
    @ParameterInfo(key: "learnable_paddings") var learnablePaddings: MLXArray?
    @ModuleInfo(key: "learnable_joint_layernorm") var learnableJointLayerNorm: LayerNorm?

    init(_ config: SpatialDINOConfig) {
        self.config = config
        self._dinov2Model.wrappedValue = MLXDinov2(
            embedDim: config.embedDim, patchSize: config.patchSize, numHeads: config.numHeads,
            numBlocks: config.numBlocks, numRegisterTokens: config.numRegisterTokens,
            targetPH: config.targetPh, targetPW: config.targetPw, layerIdxs: config.dinoLayerIdxs,
            normalize: config.dinoNormalizeTokens, mlpRatio: config.mlpRatio)

        var dimOutFeature = 0
        if config.learnableModelType == "linear" {
            self._learnableModel.wrappedValue = Conv2d(
                inputChannels: config.learnableInChannels, outputChannels: config.learnableOutChannels,
                kernelSize: IntOrPair(config.patchSize), stride: IntOrPair(config.patchSize))
            self._learnableLinearLayerNorm.wrappedValue = config.learnableAddLayerNorm
                ? LayerNorm(dimensions: config.learnableOutChannels, eps: 1e-6, affine: true)
                : nil
            dimOutFeature = config.learnableOutChannels
        } else {
            precondition(config.learnableModelType == "none", "unsupported learnable_model_type \(config.learnableModelType)")
            self._learnableModel.wrappedValue = nil
            self._learnableLinearLayerNorm.wrappedValue = nil
        }
        if config.appendPatchCenterPinhole { dimOutFeature += 3 }
        if config.appendPatchCenterPlucker { dimOutFeature += 6 }

        if config.numExtraTokens > 0 && dimOutFeature > 0 {
            self._learnablePaddings.wrappedValue = zeros([config.numExtraTokens, dimOutFeature])
        } else {
            self._learnablePaddings.wrappedValue = nil
        }
        if config.learnableAddJointLayernorm {
            let dimDino = config.embedDim * config.dinoLayerIdxs.count
            self._learnableJointLayerNorm.wrappedValue = LayerNorm(dimensions: dimDino + dimOutFeature, eps: 1e-6, affine: true)
        } else {
            self._learnableJointLayerNorm.wrappedValue = nil
        }
        super.init()
    }

    private func buildLearnableInput(_ premultipliedRGB: MLXArray, alpha: MLXArray?) -> MLXArray {
        var parts: [MLXArray] = []
        for t in config.learnableInputTypes {
            switch t {
            case "rgb":
                parts.append(config.learnableModelFirstTransformsRgb ? imagenetNormalizeNCHW(premultipliedRGB) : premultipliedRGB)
            case "alpha":
                precondition(alpha != nil, "alpha input requested but None passed")
                parts.append(alpha!)
            default:
                preconditionFailure("unsupported learnable input type \(t)")
            }
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 1)
    }

    /// - Parameters:
    ///   - premultipliedRGB: NCHW (*b, 3, h, w) in [0, 1]
    ///   - alpha: NCHW (*b, 1, h, w) in [0, 1]
    /// - Returns: out_tokens (*b, n_extra + ph*pw, d)
    func callAsFunction(premultipliedRGB: MLXArray, alpha: MLXArray? = nil) -> MLXArray {
        let ndim = premultipliedRGB.ndim
        let bShape = Array(premultipliedRGB.shape[0..<(ndim - 3)])
        let c = premultipliedRGB.shape[ndim - 3]
        let h = premultipliedRGB.shape[ndim - 2]
        let w = premultipliedRGB.shape[ndim - 1]
        precondition(c == 3, "premultiplied_rgb must have 3 channels")
        var b = 1
        for s in bShape { b *= s }
        let rgbFlat = premultipliedRGB.reshaped(b, c, h, w)
        let alphaFlat = alpha?.reshaped(b, 1, h, w)

        // ---- DINOv2 branch ----
        let dinoOut = dinov2Model(rgbFlat)
        let ph = dinoOut.ph, pw = dinoOut.pw

        func concatLayers(_ list: [MLXArray]) -> MLXArray {
            list.count > 1 ? concatenated(list, axis: -1) : list[0]
        }
        var featureParts: [MLXArray] = []
        if config.dinoUseCls { featureParts.append(concatLayers(dinoOut.clsTokens)) }
        if config.dinoUseRegisters { featureParts.append(concatLayers(dinoOut.regTokens)) }
        featureParts.append(concatLayers(dinoOut.patchTokens))
        var outFeature = featureParts.count > 1 ? concatenated(featureParts, axis: -2) : featureParts[0]

        if config.dinoNormalizeConcatTokens {
            outFeature = layerNormNonaffine(outFeature)
        }

        // ---- Learnable branch ----
        var additionalFeatures: [MLXArray] = []
        if let conv = learnableModel {
            var xInput = buildLearnableInput(rgbFlat, alpha: alphaFlat)
            xInput = xInput.transposed(0, 2, 3, 1)  // NHWC
            var y = conv(xInput)
            if let ln = learnableLinearLayerNorm { y = ln(y) }
            let dLearn = y.shape[y.ndim - 1]
            additionalFeatures.append(y.reshaped(b, ph * pw, dLearn))
        }

        // ---- Combine ----
        if !additionalFeatures.isEmpty {
            var additional = additionalFeatures.count > 1
                ? concatenated(additionalFeatures, axis: -1) : additionalFeatures[0]
            if let paddings0 = learnablePaddings {
                let paddings = broadcast(paddings0.asType(additional.dtype),
                                         to: [b, config.numExtraTokens, additional.shape[additional.ndim - 1]])
                additional = concatenated([paddings, additional], axis: 1)
            }
            outFeature = concatenated([outFeature, additional], axis: -1)
        }
        if let jointLN = learnableJointLayerNorm {
            outFeature = jointLN(outFeature)
        }
        return outFeature.reshaped(bShape + Array(outFeature.shape.dropFirst()))
    }
}
