import Testing

@testable import Ear

@Suite struct Names {
    @Test func tacoSaidTwiceWakesItHoweverItIsSpelt() {
        for words in ["taco taco", "Taco, taco.", "tacotaco", "Hey Taco Taco", "Tako taco", "塔可塔可", "他可，塔可", "taco tacos"] {
            #expect(Wake.called(words), "\(words)")
        }
    }

    @Test func itsNameOnceOrInPassingDoesNot() {
        for words in ["taco", "I'd like a taco", "taco is asleep, taco", "tacky", "可塔", ""] {
            #expect(!Wake.called(words), "\(words)")
        }
    }
}
