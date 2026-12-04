import Testing

@testable import Face

@Suite struct Spending {
    @Test func whatTheBalanceLostIsWhatWasSpentAndATopUpIsNot() {
        var ledger = Ledger()
        ledger.balance(12.21, of: "deepseek", day: "2026-12-04")
        ledger.balance(12.18, of: "deepseek", day: "2026-12-04")
        ledger.balance(50.18, of: "deepseek", day: "2026-12-04")
        ledger.balance(50.10, of: "deepseek", day: "2026-12-05")
        #expect(abs((ledger.days["deepseek"]?["2026-12-04"] ?? 0) - 0.03) < 1e-9)
        #expect(abs((ledger.days["deepseek"]?["2026-12-05"] ?? 0) - 0.08) < 1e-9)
        #expect(ledger.balances["deepseek"] == 50.10)
    }

    @Test func whatIsLeftLastsAtThePaceOfTheLastDaysOfUse() {
        var ledger = Ledger()
        for (day, yuan) in [("2026-11-20", 9.0), ("2026-12-01", 1.0), ("2026-12-02", 2.0), ("2026-12-03", 3.0)] {
            ledger.spent(yuan, on: "moss", day: day)
        }
        ledger.balances["moss"] = 20
        let spend = ledger.spend(of: "moss", today: "2026-12-03", week: 3)
        #expect(spend.pace == 2)
        #expect(spend.days == 10)
        #expect(spend.today == 3)
    }

    @Test func withNoBalanceOrNoUseThereIsNoTelling() {
        var ledger = Ledger()
        ledger.spent(1, on: "moss", day: "2026-12-04")
        #expect(ledger.spend(of: "moss", today: "2026-12-04").days == nil)
        ledger = Ledger()
        ledger.balance(5, of: "deepseek", day: "2026-12-04")
        #expect(ledger.spend(of: "deepseek", today: "2026-12-04").days == nil)
    }

    @Test func howLongIsSaidInWhatAPersonCountsIn() {
        #expect(Spend.lasting(0.4) == "Less than a day")
        #expect(Spend.lasting(5.2) == "About 5 days")
        #expect(Spend.lasting(30) == "About 4 weeks")
        #expect(Spend.lasting(300) == "About 10 months")
        #expect(Spend.lasting(2000) == "Years")
        #expect(Spend.yuan(0.004) == "under \u{00A5}0.01")
        #expect(Spend.yuan(5.7) == "\u{00A5}5.70")
    }
}
