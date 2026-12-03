import Foundation
import Wire

signal(SIGPIPE, SIG_IGN)
Wire.carry(from: STDIN_FILENO, to: STDOUT_FILENO)
