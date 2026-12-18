import Foundation
import MLX

/// MetalStudio's native FLiTo inference engine.
///
/// Pure Swift + MLX Swift port of the MLX inference path in Apple's
/// `ml-flito` (research use only; see LICENSE_MODEL).
public enum FlitoEngine {
    public static let version = "0.2.0-dev"

    /// Human-readable description of the MLX device the engine will use.
    public static var deviceDescription: String {
        "\(Device.defaultDevice().deviceType) (active GPU memory: \(Memory.activeMemory) bytes)"
    }
}
