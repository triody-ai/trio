import Foundation
import Sessions

struct TurnOutput {
    private(set) var thread: String?
    private(set) var finished = false
    private(set) var error: String?
    private(set) var answer: String?
    private(set) var used = 0
    private(set) var doing: Doing?
    private(set) var said: [Said] = []

    private struct Event: Decodable {
        struct Failure: Decodable { let message: String }
        struct Item: Decodable {
            struct Change: Decodable { let path: String }
            let type: String
            let text: String?, command: String?, query: String?, server: String?, tool: String?, status: String?
            let changes: [Change]?
            let exit_code: Int?

            var doing: Doing? {
                switch type {
                case "command_execution": Doing(tool: "Shell", what: command ?? "")
                case "file_change": Doing(tool: "Edit", what: changes?.map(\.path).joined(separator: ", ") ?? "")
                case "web_search": Doing(tool: "Search", what: query ?? "")
                case "mcp_tool_call": Doing(tool: tool ?? "MCP", what: server ?? "")
                default: nil
                }
            }

            var failed: Bool { status == "failed" || (exit_code.map { $0 != 0 } ?? false) }
        }

        let type: String
        let thread_id: String?, message: String?, error: Failure?, item: Item?
    }

    init(codex data: Data) {
        let decoder = JSONDecoder()
        for line in data.split(separator: UInt8(ascii: "\n")) {
            guard let event = try? decoder.decode(Event.self, from: line) else { continue }
            switch event.type {
            case "thread.started":
                if let id = event.thread_id, UUID(uuidString: id) != nil { thread = id }
            case "error", "turn.failed":
                error = event.error?.message ?? event.message ?? error
            case "turn.completed":
                finished = true
            case "item.started", "item.updated":
                if let tool = event.item?.doing { doing = tool }
            case "item.completed":
                if let item = event.item, let tool = item.doing {
                    used += 1
                    doing = tool
                    if case .tools(let run, let failures)? = said.last {
                        said[said.count - 1] = .tools(run + [tool], failed: failures + (item.failed ? 1 : 0))
                    } else {
                        said.append(.tools([tool], failed: item.failed ? 1 : 0))
                    }
                } else if event.item?.type == "agent_message", let text = event.item?.text, !text.isEmpty {
                    answer = text
                    said.append(.claude(text))
                }
            default:
                break
            }
        }
    }

    init(dsh data: Data) {
        // The headless profile writes the final assistant message as plain text.
        finished = true
        let text = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        if !text.isEmpty {
            answer = text
            said = [.claude(text)]
        }
    }
}
