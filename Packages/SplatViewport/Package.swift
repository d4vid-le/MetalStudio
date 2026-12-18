// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "SplatViewport",
    platforms: [
        .macOS(.v27)
    ],
    products: [
        .library(name: "SplatViewport", targets: ["SplatViewport"])
    ],
    dependencies: [
        .package(url: "https://github.com/scier/MetalSplatter.git", from: "1.0.1"),
        .package(path: "../FlitoEngine"),
    ],
    targets: [
        .target(
            name: "SplatViewport",
            dependencies: [
                .product(name: "MetalSplatter", package: "MetalSplatter"),
                .product(name: "SplatIO", package: "MetalSplatter"),
                .product(name: "FlitoEngine", package: "FlitoEngine"),
            ]
        )
    ]
)
