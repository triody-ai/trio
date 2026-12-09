import Foundation
import Sessions

/// Offline result graphics, drawn from the session's own figures.
public enum ResultFilm {
    static func isWeather(_ row: Row) -> Bool {
        let title = row.name.lowercased()
        return ["天气", "气温", "降雨", "weather", "forecast"].contains(where: title.contains)
    }

    private static func escape(_ value: String) -> String {
        value.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;").replacingOccurrences(of: ">", with: "&gt;")
    }

    private struct Day {
        let date: String, sky: String
        let low: Double, high: Double
        let rain: Int
    }

    private static func days(in report: String) -> [Day] {
        var indices: (Int, Int, Int, Int)?
        var days: [Day] = []
        for line in report.components(separatedBy: .newlines) {
            guard line.contains("|") else {
                if !days.isEmpty { break }
                indices = nil
                continue
            }
            let cells = line.trimmingCharacters(in: .whitespaces).trimmingCharacters(in: CharacterSet(charactersIn: "|"))
                .components(separatedBy: "|").map { $0.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "**", with: "") }
            if let date = cells.firstIndex(of: "日期"), let sky = cells.firstIndex(of: "天气"),
               let temp = cells.firstIndex(where: { $0.contains("气温") }), let rain = cells.firstIndex(where: { $0.contains("降水概率") }) {
                indices = (date, sky, temp, rain)
                continue
            }
            guard let (date, sky, temp, rain) = indices, cells.count > max(date, sky, temp, rain),
                  cells[date].contains(where: \.isNumber),
                  cells[temp].contains("℃") || cells[temp].contains("°C") || report.contains("气温（℃）"),
                  let p = Int(cells[rain].trimmingCharacters(in: CharacterSet(charactersIn: "%％ "))), (0...100).contains(p) else { continue }
            let values = cells[temp].matches(of: /-?\d+(?:\.\d+)?/).compactMap { Double($0.output) }
            guard values.count == 2, values[0] <= values[1] else { continue }
            days.append(Day(date: cells[date], sky: cells[sky], low: values[0], high: values[1], rain: p))
        }
        return days
    }

    private static func number(_ value: Double) -> String {
        value.formatted(.number.locale(Locale(identifier: "en_US_POSIX")).precision(.fractionLength(0...1)))
    }

    private static func forecast(_ days: [Day], title: String, project: String, report: String) -> String {
        let wet = days.max { $0.rain < $1.rain }!
        let cold = days.min { $0.low < $1.low }!
        let floor = days.map(\.low).min()!, ceiling = days.map(\.high).max()!
        let step = 472.0 / Double(days.count)
        func x(_ i: Int) -> Double { 24 + (Double(i) + 0.5) * step }
        func y(_ t: Double) -> Double { 124 - (t - floor) / max(1, ceiling - floor) * 82 }
        var graph = "", high = [String](), low = [String](), marks = ""
        for (i, d) in days.enumerated() {
            let px = x(i), top = y(d.high), bottom = y(d.low)
            high.append("\(px),\(top)")
            low.append("\(px),\(bottom)")
            let bar = Double(d.rain) * 0.53
            graph += """
            <path d="M\(px) 22V229" class="guide"/><text x="\(px)" y="254">\(escape(d.date))</text>
            <rect x="\(px-12)" y="\(224-bar)" width="24" height="\(bar)" rx="2" fill="\(d.rain == wet.rain ? "#1d6662" : "#92b6a9")" class="bar" style="animation-delay:\(i*45)ms"/>
            <text x="\(px)" y="\(217-bar)">\(d.rain)%</text>
            """
            marks += """
            <circle cx="\(px)" cy="\(top)" r="3.5" fill="#ba492b"/><circle cx="\(px)" cy="\(bottom)" r="3" fill="#756153"/>
            <text x="\(px)" y="\(top-9)" class="hot">\(number(d.high))°</text><text x="\(px)" y="\(bottom+17)">\(number(d.low))°</text>
            """
        }
        let placeTitle = title.replacingOccurrences(of: #"^(?:请帮我|帮我|请)?(?:查一下|查询|看看)\s*"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: "的天气情况", with: "天气")
        let guidance = report.components(separatedBy: .newlines)
            .map { $0.replacingOccurrences(of: "**", with: "") }
            .first { $0.hasPrefix("要带的东西：") || $0.hasPrefix("出行建议：") }
            .flatMap { $0.split(separator: "：", maxSplits: 1).last }
            .flatMap { $0.components(separatedBy: "——").first }
        let note = guidance.map { "<footer><b>出行</b><span>" + escape($0) + "</span></footer>" } ?? ""
        let band = (high + low.reversed()).joined(separator: " ")
        return """
        <header><b>taco</b><span>\(escape(project))</span></header>
        <h1>\(escape(placeTitle))</h1><div class="period">\(escape(days[0].date)) — \(escape(days.last!.date))</div>
        <section class="metrics"><article><label>最高降水概率</label><strong>\(wet.rain)<em>%</em></strong><small>\(escape(wet.date)) · \(escape(wet.sky))</small></article>
        <article><label>最低气温</label><strong>\(number(cold.low))<em>°C</em></strong><small>\(escape(cold.date)) · \(escape(cold.sky))</small></article></section>
        <div class="legend"><b>逐日预报</b><span>高温 <i></i> 低温 <i class="low"></i> 降水概率 <i class="rain"></i></span></div>
        <svg viewBox="0 0 520 268" role="img" aria-label="逐日高低气温及降水概率"><path d="M24 224H496" class="guide"/>\(graph)
        <polygon points="\(band)" fill="#dfb599" opacity=".34"/><polyline points="\(low.joined(separator: " "))" stroke="#756153" class="trace"/>
        <polyline points="\(high.joined(separator: " "))" stroke="#ba492b" class="trace"/>\(marks)</svg>\(note)
        """
    }

    public static func page(for row: Row, said: [Said] = []) -> String {
        let project = (row.cwd as NSString).lastPathComponent
        let replies = said.compactMap { if case .claude(let text) = $0 { text } else { nil } }
        var body: String?
        if isWeather(row) {
            for reply in ([row.said ?? ""] + replies.reversed()) {
                let series = days(in: reply)
                if (2...9).contains(series.count) {
                    body = forecast(series, title: row.name, project: project, report: reply)
                    break
                }
            }
        }
        if body == nil {
            let lines = (row.said ?? replies.last ?? "").components(separatedBy: .newlines)
                .map { $0.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "**", with: "") }.filter { !$0.isEmpty }
            body = "<header><b>taco</b><span>\(escape(project))</span></header><h1>\(escape(row.name))</h1><div class='notes'>"
                + lines.map { "<p>" + escape($0) + "</p>" }.joined() + "</div>"
        }
        return """
        <!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
        *{box-sizing:border-box}html{background:#eae5d8;color:#302a25;font:16px -apple-system,"PingFang SC",sans-serif}body{margin:0}
        main{max-width:680px;margin:auto;padding:clamp(20px,5vw,36px);min-height:100vh;background:radial-gradient(ellipse at top right,#f4ecdf,transparent 65%)}
        header,.legend,.period,label,small,svg text{font-family:ui-monospace,"PingFang SC",monospace}
        header,.legend{display:flex;justify-content:space-between;align-items:center}header{border-top:3px solid #302a25;border-bottom:1px solid #a49b89;padding:9px 0;color:#675e50;font-size:12px}
        header b{font:bold 20px Georgia,serif;color:#993f26}h1{font:600 clamp(27px,6.4vw,42px)/1.16 "Songti SC",Georgia,serif;letter-spacing:-.045em;margin:24px 0 8px;overflow-wrap:anywhere}
        .period{color:#645749;font-size:14px;letter-spacing:.06em}.metrics{display:grid;grid-template-columns:1fr 1fr;border-block:1px solid #aaa08c;margin:20px 0;padding:15px 0}
        article+article{border-left:1px solid #bfb5a2;padding-left:22px}label,small{display:block;font-size:13px}strong{display:block;font:normal clamp(40px,9vw,57px)/1.08 Georgia,serif;letter-spacing:-.05em;color:#205e58}article+article strong{color:#794e38}em{font:normal .48em Georgia}
        small{margin-top:6px;color:#5a5247}.legend{font-size:13px}.legend span{font-size:11px}.legend i{display:inline-block;width:11px;height:3px;background:#ba492b;vertical-align:middle}.legend i.low{background:#756153}.legend i.rain{height:8px;background:#458078}
        svg{display:block;width:100%;height:auto;margin-top:5px}svg text{text-anchor:middle;fill:#453f36;font-size:13px}svg .hot{fill:#92371e}.guide{stroke:#b9ae9a;stroke-width:.7;stroke-dasharray:2 4}.trace{fill:none;stroke-width:2}.bar{transform-box:fill-box;transform-origin:bottom;animation:grow .65s backwards}.notes p{padding:13px 0;border-top:1px solid #b6ab97;margin:0;line-height:1.55;overflow-wrap:anywhere}.notes p:first-child{font-size:20px;color:#79452f}.notes{margin-top:20px}
        footer{border-block:1px solid #aba08f;padding:13px 0;display:flex;align-items:baseline;gap:18px;line-height:1.5;font-size:15px}footer b{white-space:nowrap;color:#79452f}@keyframes grow{from{transform:scaleY(0)}}@media(prefers-reduced-motion:reduce){.bar{animation:none}}
        </style></head><body><main>\(body ?? "")</main></body></html>
        """
    }
}
