// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "island",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "taco", targets: ["taco"]),
        .executable(name: "taco-hook", targets: ["taco-hook"]),
    ],
    targets: [
        .target(name: "Wire"),
        .target(name: "Sessions"),
        .target(name: "Hooks", dependencies: ["Sessions", "Wire"]),
        .target(name: "Hand", dependencies: ["Sessions"]),
        .target(name: "Face", dependencies: ["Sessions", "Hand"]),
        .target(name: "Moss"),
        .target(name: "Ear"),
        .target(name: "Eye"),
        .target(name: "Pen", dependencies: ["Eye"]),
        .executableTarget(name: "taco", dependencies: ["Sessions", "Hooks", "Hand", "Wire", "Face", "Moss", "Ear", "Eye", "Pen"]),
        .executableTarget(name: "taco-hook", dependencies: ["Wire"]),
        .testTarget(name: "SessionsTests", dependencies: ["Sessions"]),
        .testTarget(name: "HooksTests", dependencies: ["Hooks", "Sessions", "Wire"]),
        .testTarget(name: "HandTests", dependencies: ["Hand", "Sessions"]),
        .testTarget(name: "FaceTests", dependencies: ["Face", "Hand", "Sessions", "taco"]),
        .testTarget(name: "MossTests", dependencies: ["Moss"]),
        .testTarget(name: "EarTests", dependencies: ["Ear"]),
        .testTarget(name: "EyeTests", dependencies: ["Eye"]),
        .testTarget(name: "PenTests", dependencies: ["Pen", "Eye"]),
    ]
)
