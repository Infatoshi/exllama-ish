// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "EXL4",
    platforms: [
        .iOS(.v16),
        .macOS(.v13)
    ],
    products: [
        .library(
            name: "EXL4",
            targets: ["EXL4"]
        ),
    ],
    targets: [
        .target(
            name: "EXL4",
            path: "Sources/EXL4",
            resources: [
                .process("Resources")
            ]
        ),
        .testTarget(
            name: "EXL4Tests",
            dependencies: ["EXL4"],
            path: "Tests"
        ),
    ]
)
