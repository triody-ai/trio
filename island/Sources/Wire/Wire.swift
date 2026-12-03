import Foundation

/// The socket Claude Code's hooks find taco at, and the bytes that cross it.
///
/// A hook is one connection: the hook's JSON goes in, the hook's answer comes out, and either side
/// closing ends it.  The socket is the user's alone (0600), so nobody else on the machine can say a
/// session's events or answer what one asks.
public enum Wire {
    public struct Failed: Error, CustomStringConvertible {
        public let description: String
    }

    public static var path: String {
        if let path = ProcessInfo.processInfo.environment["TACO_SOCK"] { return path }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/taco/hook.sock").path
    }

    /// A hook of Claude Code's, carried to taco and its answer carried back.  With no taco there is
    /// no answer, and Claude Code goes on as if the hook were not there.
    public static func carry(from input: Int32, to output: Int32, at path: String = Wire.path) {
        // Claude Code may leave the hook's stdin open, so what it wrote is whole when it parses.
        let said = read(input) { (try? JSONSerialization.jsonObject(with: $0)) != nil }
        guard let fd = dial(path) else { return }
        defer { close(fd) }
        guard write(fd, said) else { return }
        shutdown(fd, SHUT_WR)
        _ = write(output, read(fd))
    }

    public static func dial(_ path: String) -> Int32? {
        guard let address = address(path) else { return nil }
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { return nil }
        quiet(fd)
        guard with(address, { Darwin.connect(fd, $0, $1) }) == 0 else {
            close(fd)
            return nil
        }
        return fd
    }

    public static func listen(at path: String) throws -> Int32 {
        // The socket is made in a directory nobody else can enter, given its mode there, and only
        // then moved to where it is looked for: it is 0600 from the moment anyone can find it.  The
        // process's mask would do it in one step, but the mask is everybody's, and whatever else
        // made a file meanwhile would be made with it.
        let nest = path + ".\(getpid())"
        let made = nest + "/s"
        guard let address = address(made) else { throw Failed(description: "too long for a socket: \(path)") }
        if let fd = dial(path) {
            close(fd)
            throw Failed(description: "taco is listening at \(path) already")
        }
        try FileManager.default.createDirectory(
            atPath: (path as NSString).deletingLastPathComponent,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        let fd = socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw Failed(description: String(cString: strerror(errno))) }
        rmdir(nest)  // what a taco that died left behind, here and where the socket goes
        defer { rmdir(nest) }
        guard mkdir(nest, 0o700) == 0, with(address, { Darwin.bind(fd, $0, $1) }) == 0, chmod(made, 0o600) == 0,
            rename(made, path) == 0, Darwin.listen(fd, 64) == 0
        else {
            let why = String(cString: strerror(errno))
            unlink(made)
            close(fd)
            throw Failed(description: "\(path): \(why)")
        }
        return fd
    }

    /// What `fd` gives until it ends, or until what it gave is `whole`.
    public static func read(_ fd: Int32, until whole: (Data) -> Bool = { _ in false }) -> Data {
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 1 << 16)
        while true {
            let n = Darwin.read(fd, &buffer, buffer.count)
            if n > 0 {
                data.append(buffer, count: n)
                if whole(data) { break }
            } else if n == 0 || errno != EINTR {
                break
            }
        }
        return data
    }

    @discardableResult
    public static func write(_ fd: Int32, _ data: Data) -> Bool {
        data.withUnsafeBytes { bytes in
            var sent = 0
            while sent < bytes.count {
                let n = Darwin.write(fd, bytes.baseAddress! + sent, bytes.count - sent)
                if n > 0 { sent += n } else if errno != EINTR { return false }
            }
            return true
        }
    }

    /// A peer that went away is an error to read, not a signal that ends the program.
    public static func quiet(_ fd: Int32) {
        var on: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, socklen_t(MemoryLayout<Int32>.size))
    }

    private static func address(_ path: String) -> sockaddr_un? {
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = Array(path.utf8)
        guard bytes.count < MemoryLayout.size(ofValue: address.sun_path) else { return nil }
        withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: bytes) }
        return address
    }

    private static func with<T>(_ address: sockaddr_un, _ body: (UnsafePointer<sockaddr>, socklen_t) -> T) -> T {
        var address = address
        return withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { body($0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
        }
    }
}
