import Foundation

/// Whoever is at the far end of a call: what it says comes out as it is said, and it is told what
/// taco says and what the microphone hears.  MOSS-Live is one (`Socket`); cesium serving a
/// full-duplex model will be another, and `Call` will read it the same way.
public protocol Party: AnyObject, Sendable {
    var heard: AsyncStream<Heard> { get }
    func say(_ say: Say)
    /// What the microphone hears: PCM16, 16 kHz, a frame of 20 ms at a time.
    func send(_ sound: Data)
    func close()
    /// Why the far end would not open the line; nil where it did, or did not say.
    var refused: Refusal? { get }
    /// How long a message takes to cross the line and come back, in seconds; nil where it did
    /// not come back.
    func ping(within seconds: Double) async -> Double?
}

public enum Refusal: Error, Sendable {
    /// It does not take the key.
    case key
    /// The account the key is of has nothing left to spend.
    case credit
}

extension Socket: Party {}
