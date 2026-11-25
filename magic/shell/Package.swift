// swift-tools-version: 6.2
import PackageDescription

// The shell of cesium-magic: what has to follow the Mac's own clock (capture, playback, the island),
// and nothing a plugin could be.  Everything is in the library, so that it can be tested; the executable
// only starts it.  `./build.sh` makes the app.
let package = Package(
    name: "cesium-magic",
    platforms: [.macOS(.v26)],
    targets: [
        .target(name: "Shell", path: "Sources/Shell"),
        .executableTarget(name: "cesium-magic", dependencies: ["Shell"], path: "Sources/cesium-magic"),
        .testTarget(name: "ShellTests", dependencies: ["Shell"], path: "Tests/ShellTests"),
    ],
    swiftLanguageModes: [.v5]
)
