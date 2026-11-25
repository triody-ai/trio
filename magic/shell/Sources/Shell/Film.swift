import CoreMedia
import Foundation
import VideoToolbox

// Pictures into video: H.264, a frame at a time, as its byte stream (Annex B), which is what a model that
// watches is sent.  A frame that stands alone (a keyframe) carries the parameter sets it is read with, the
// first frame is one, and no frame waits for a later one.

final class Film {
    /// A frame, encoded: called from the encoder's own thread.
    var send: (Data) -> Void = { _ in }

    private let session: VTCompressionSession
    private let fps: Int
    /// Frames from one that stands alone to the next.
    private let every: Int
    private var count = 0

    init?(width: Int, height: Int, fps: Int, alone seconds: Int, kbps: Int) {
        var made: VTCompressionSession?
        let status = VTCompressionSessionCreate(
            allocator: nil, width: Int32(width), height: Int32(height), codecType: kCMVideoCodecType_H264,
            encoderSpecification: nil, imageBufferAttributes: nil, compressedDataAllocator: nil,
            outputCallback: nil, refcon: nil, compressionSessionOut: &made)
        guard status == noErr, let made else { return nil }
        (session, self.fps, every) = (made, fps, fps * seconds)
        let set = { (key: CFString, value: CFTypeRef) in _ = VTSessionSetProperty(made, key: key, value: value) }
        set(kVTCompressionPropertyKey_RealTime, kCFBooleanTrue)
        set(kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanFalse)
        set(kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_H264_High_AutoLevel)
        set(kVTCompressionPropertyKey_AverageBitRate, NSNumber(value: kbps * 1000))
        set(kVTCompressionPropertyKey_ExpectedFrameRate, NSNumber(value: fps))
        set(kVTCompressionPropertyKey_MaxKeyFrameInterval, NSNumber(value: every))
        VTCompressionSessionPrepareToEncodeFrames(made)
    }

    deinit { VTCompressionSessionInvalidate(session) }

    func encode(_ pixels: CVPixelBuffer) {
        let alone = count % every == 0
        let time = CMTime(value: CMTimeValue(count), timescale: CMTimeScale(fps))
        count += 1
        let properties = alone ? [kVTEncodeFrameOptionKey_ForceKeyFrame: kCFBooleanTrue] as CFDictionary : nil
        VTCompressionSessionEncodeFrame(
            session, imageBuffer: pixels, presentationTimeStamp: time, duration: .invalid,
            frameProperties: properties, infoFlagsOut: nil
        ) { [weak self] status, _, sample in
            guard status == noErr, let sample, let frame = Film.stream(sample) else { return }
            self?.send(frame)
        }
    }

    /// A frame as the encoder gives it (each unit with its length before it, the parameter sets kept apart),
    /// as a byte stream: each unit after a start code, the parameter sets first in a frame that stands alone.
    static func stream(_ sample: CMSampleBuffer) -> Data? {
        guard let format = sample.formatDescription, let block = sample.dataBuffer, let units = try? block.dataBytes() else { return nil }
        let start = Data([0, 0, 0, 1])
        var out = Data(capacity: units.count + 64)
        var sets = 0
        var prefix: Int32 = 4
        CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
            format, parameterSetIndex: 0, parameterSetPointerOut: nil, parameterSetSizeOut: nil,
            parameterSetCountOut: &sets, nalUnitHeaderLengthOut: &prefix)
        let attachments = CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false) as? [[CFString: Any]]
        let alone = !((attachments?.first?[kCMSampleAttachmentKey_NotSync] as? Bool) ?? false)
        if alone {
            for index in 0..<sets {
                var bytes: UnsafePointer<UInt8>?
                var size = 0
                let status = CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
                    format, parameterSetIndex: index, parameterSetPointerOut: &bytes, parameterSetSizeOut: &size,
                    parameterSetCountOut: nil, nalUnitHeaderLengthOut: nil)
                guard status == noErr, let bytes else { return nil }
                out.append(start)
                out.append(bytes, count: size)
            }
        }
        var at = units.startIndex
        while at + Int(prefix) <= units.endIndex {
            var length = 0
            for byte in units[at..<(at + Int(prefix))] { length = length << 8 | Int(byte) }
            at += Int(prefix)
            guard length > 0, at + length <= units.endIndex else { return nil }
            out.append(start)
            out.append(units[at..<(at + length)])
            at += length
        }
        return out
    }
}
