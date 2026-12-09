import Hand
import Sessions
import Testing

struct ResultFilmTests {
    @Test func followUpRetainsMeasuredForecast() {
        let row = Row(id: "a", name: "天气", cwd: "/demo", said: "嗨")
        let forecast = """
        | 日期 | 天气 | 气温 | 降水概率 |
        |---|---|---|---|
        | 12/14 | 小雨 | -2 ~ 3℃ | 42% |
        | 12/15 | 小雪 | -4 ~ 0℃ | 86% |
        """
        let html = ResultFilm.page(for: row, said: [.claude(forecast), .you("hi"), .claude("嗨")])
        #expect(html.contains("86<em>%"))
        #expect(html.contains("-4<em>°C"))
        #expect(html.contains("12/14"))
        #expect(!ResultFilm.page(for: row).contains("<polyline"))
    }
}
