import Foundation
import FlitoEngine

@main
struct FlitoCLI {
    static func main() async throws {
        print("flito-cli \(FlitoEngine.version) — device: \(FlitoEngine.deviceDescription)")
    }
}
