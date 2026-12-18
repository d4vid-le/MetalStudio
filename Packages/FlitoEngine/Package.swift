// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "FlitoEngine",
    platforms: [
        .macOS(.v27)
    ],
    products: [
        .library(name: "FlitoEngine", targets: ["FlitoEngine"]),
        .executable(name: "flito-cli", targets: ["FlitoCLI"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", from: "0.33.1"),
    ],
    targets: [
        .target(
            name: "FlitoEngine",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXLinalg", package: "mlx-swift"),
            ]
        ),
        .executableTarget(
            name: "FlitoCLI",
            dependencies: ["FlitoEngine"]
        ),
        .testTarget(
            name: "FlitoEngineTests",
            dependencies: ["FlitoEngine"]
        ),
    ]
)
