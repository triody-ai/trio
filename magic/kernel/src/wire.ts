// The wire between the shell and the kernel: frames on the kernel's stdin and stdout.
//
// A frame is `u32 length | u8 type | body`, little-endian, the length counting the type and the body.
//   type 0, a message: JSON, an object with an `op`.
//   type 1, a chunk:   `u32 stream | f64 at | data`, an element of the stream of that number.
// The shell's side is magic/shell/Sources/Shell/Wire.swift, and says the same.

import type { Readable, Writable } from 'node:stream'
import type { Chunk } from './stream.ts'

export interface Message {
  op: string
  [key: string]: unknown
}

export type Frame = { message: Message } | { stream: number; chunk: { at: number; data: Uint8Array } }

const MESSAGE = 0
const CHUNK = 1
const text = new TextEncoder()

function frame(type: number, ...parts: Uint8Array[]): Uint8Array {
  const length = 1 + parts.reduce((n, part) => n + part.byteLength, 0)
  const out = new Uint8Array(4 + length)
  const view = new DataView(out.buffer)
  view.setUint32(0, length, true)
  out[4] = type
  let at = 5
  for (const part of parts) {
    out.set(part, at)
    at += part.byteLength
  }
  return out
}

export function encodeMessage(message: Message): Uint8Array {
  return frame(MESSAGE, text.encode(JSON.stringify(message)))
}

export function encodeChunk(stream: number, chunk: Chunk): Uint8Array {
  const head = new Uint8Array(12)
  const view = new DataView(head.buffer)
  view.setUint32(0, stream, true)
  view.setFloat64(4, chunk.at, true)
  return frame(CHUNK, head, typeof chunk.data === 'string' ? text.encode(chunk.data) : chunk.data)
}

/** Bytes as they come, however they were cut, into the frames they carry. */
export class Decoder {
  private pending = new Uint8Array(0)

  push(bytes: Uint8Array): Frame[] {
    let buffer = bytes
    if (this.pending.byteLength) {
      buffer = new Uint8Array(this.pending.byteLength + bytes.byteLength)
      buffer.set(this.pending)
      buffer.set(bytes, this.pending.byteLength)
    }
    const frames: Frame[] = []
    let at = 0
    while (buffer.byteLength - at >= 4) {
      const length = new DataView(buffer.buffer, buffer.byteOffset + at, 4).getUint32(0, true)
      if (buffer.byteLength - at - 4 < length) break
      const type = buffer[at + 4]
      const body = buffer.subarray(at + 5, at + 4 + length)
      if (type === MESSAGE) {
        frames.push({ message: JSON.parse(new TextDecoder().decode(body)) })
      } else if (type === CHUNK) {
        const view = new DataView(body.buffer, body.byteOffset, 12)
        frames.push({
          stream: view.getUint32(0, true),
          chunk: { at: view.getFloat64(4, true), data: new Uint8Array(body.subarray(12)) }, // its own bytes
        })
      }
      at += 4 + length
    }
    this.pending = new Uint8Array(buffer.subarray(at))
    return frames
  }
}

/** One end of the wire: frames out, frames in. */
export class Wire {
  onmessage: (message: Message) => void = () => {}
  onchunk: (stream: number, chunk: { at: number; data: Uint8Array }) => void = () => {}
  onclose: () => void = () => {}
  private readonly output: Writable

  constructor(input: Readable, output: Writable) {
    this.output = output
    const decoder = new Decoder()
    input.on('data', (bytes: Uint8Array) => {
      for (const frame of decoder.push(bytes)) {
        if ('message' in frame) this.onmessage(frame.message)
        else this.onchunk(frame.stream, frame.chunk)
      }
    })
    input.on('end', () => this.onclose())
  }

  send(message: Message): void {
    this.output.write(encodeMessage(message))
  }

  sendChunk(stream: number, chunk: Chunk): void {
    this.output.write(encodeChunk(stream, chunk))
  }
}
