import Foundation
import Testing

@testable import Hooks

@Suite struct Plugins {
    private func room() throws -> (dir: String, bridge: String) {
        let room = FileManager.default.temporaryDirectory.appendingPathComponent("taco-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: room.appendingPathComponent("app"), withIntermediateDirectories: true)
        let bridge = room.appendingPathComponent("app/taco-hook")
        try "one".write(to: bridge, atomically: true, encoding: .utf8)
        return (room.appendingPathComponent("support/plugin").path, bridge.path)
    }

    @Test func theMarketplaceHasOnePluginAndItsHooks() throws {
        let files = Plugin.files(bridge: "/kept/taco-hook", version: "1.2.3")
        #expect(Set(files.keys) == [".claude-plugin/marketplace.json", "taco/.claude-plugin/plugin.json", "taco/hooks/hooks.json"])
        let market = try JSONSerialization.jsonObject(with: #require(files[".claude-plugin/marketplace.json"])) as? [String: Any]
        #expect(market?["name"] as? String == "taco")
        #expect((market?["plugins"] as? [[String: String]])?.first?["source"] == "./taco")
        let plugin = try JSONSerialization.jsonObject(with: #require(files["taco/.claude-plugin/plugin.json"])) as? [String: Any]
        #expect(plugin?["version"] as? String == "1.2.3")
        #expect(files["taco/hooks/hooks.json"] == hookSettings(bridge: "/kept/taco-hook"))
    }

    @Test func theHooksRunACopyOfTheBridgeThatStaysWhereItIs() throws {
        let (dir, bridge) = try room()
        let plugin = try Plugin.write(at: dir, bridge: bridge, version: "1")
        let kept = (dir as NSString).deletingLastPathComponent + "/taco-hook"
        #expect(plugin == dir + "/taco")
        #expect(try String(contentsOfFile: kept, encoding: .utf8) == "one")
        #expect(try Data(contentsOf: URL(fileURLWithPath: plugin + "/hooks/hooks.json")) == hookSettings(bridge: kept))
    }

    @Test func aNewerAppLeavesANewerBridge() throws {
        let (dir, bridge) = try room()
        try Plugin.write(at: dir, bridge: bridge, version: "1")
        try "two".write(toFile: bridge, atomically: true, encoding: .utf8)
        try Plugin.write(at: dir, bridge: bridge, version: "2")
        #expect(try String(contentsOfFile: (dir as NSString).deletingLastPathComponent + "/taco-hook", encoding: .utf8) == "two")
    }
}
