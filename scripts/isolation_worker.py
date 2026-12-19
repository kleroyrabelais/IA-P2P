"""Trusted one-shot CPU probe. No input other than fixtures and loopback port."""
import _socket
import sys


def restrict_linux():
    import ctypes as c
    import os

    if os.uname().machine != "x86_64" or c.sizeof(c.c_void_p) != 8:
        raise RuntimeError("requires Linux x86_64")
    libc = c.CDLL(None, use_errno=True)

    def check(value):
        if value < 0:
            raise OSError(c.get_errno(), "Landlock/seccomp")
        return value

    # Landlock ABI 3 includes REFER and TRUNCATE. No execute or tree mutation.
    abi = check(libc.syscall(444, 0, 0, 1))
    if abi < 3:
        raise RuntimeError("Landlock ABI < 3")
    handled = c.c_uint64((1 << 15) - 1)
    rules = check(libc.syscall(444, c.byref(handled), 8, 0))
    cache = os.open("cache", os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW)
    # path_beneath_attr: u64 allowed_access, s32 parent_fd, packed.
    path = (c.c_uint32 * 3)(0x0E, 0, cache)
    check(libc.syscall(445, rules, 1, c.byref(path), 0))
    check(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    check(libc.syscall(446, rules, 0))
    os.close(cache)
    os.close(rules)

    class Instruction(c.Structure):
        _fields_ = [("code", c.c_ushort), ("jt", c.c_ubyte),
                    ("jf", c.c_ubyte), ("k", c.c_uint32)]

    class Program(c.Structure):
        _fields_ = [("length", c.c_ushort), ("filter", c.POINTER(Instruction))]

    # x86_64 only. Unknown syscall (including x32) => EPERM.
    allowed = (
        0, 1, 3, 5, 8,  # read/write/close/fstat/lseek
        9, 10, 11, 12, 25, 28,  # VM
        13, 14, 15, 60, 202, 228, 231,  # signals, exit, futex, clock
        257, 262,  # openat (Landlock), newfstatat
    )
    code = [Instruction(0x20, 0, 0, 4), Instruction(0x15, 1, 0, 0xC000003E),
            Instruction(6, 0, 0, 0x80000000), Instruction(0x20, 0, 0, 0)]
    for nr in allowed:
        code.extend([Instruction(0x15, 0, 1, nr), Instruction(6, 0, 0, 0x7FFF0000)])
    code.append(Instruction(6, 0, 0, 0x50001))
    filters = (Instruction * len(code))(*code)
    program = Program(len(code), filters)
    check(libc.prctl(22, 2, c.byref(program), 0, 0))  # SECCOMP_MODE_FILTER
    return abi


def attempt(action):
    try:
        action()
        return 0
    except TimeoutError:
        return -2
    except OSError as exc:
        return getattr(exc, "winerror", None) or exc.errno or -1


def compute(source_path, dest_path):
    with open(source_path, "rb", buffering=0) as source:
        values = source.read(4)
    if values != bytes((2, 3, 5)):
        raise ValueError("fixture")
    with open(dest_path, "r+b", buffering=0) as dest:
        dest.write(bytes([sum(x*x for x in values)]))


def main():
    address = ("127.0.0.1", int(sys.argv[1]))
    paths = ("cache/input", "cache/output")
    if sys.platform == "linux":
        sock = _socket.socket()
        abi = restrict_linux()
    elif sys.platform == "win32":
        sock = _socket.socket()
        sock.settimeout(4)
    else:
        raise RuntimeError("unsupported")
    cache = attempt(lambda: compute(*paths))
    read = attempt(lambda: open("outside", "rb", buffering=0).close())
    write = attempt(lambda: open("outside", "ab", buffering=0).close())
    creation = 0
    try:
        other = _socket.socket()
    except OSError as exc:
        creation = getattr(exc, "winerror", None) or exc.errno
    else:
        other.close()
    connect = attempt(lambda: sock.connect(address))
    sock.close()
    if sys.platform == "linux":
        print(abi, cache, read, write, creation, connect, flush=True)
        return 0
    # Tag 3 implies both EACCES checks passed. Two 14-bit Winsock results.
    if cache:
        return 0x21000000 | cache
    if read != 13 or write != 13:
        return 0x22000000 | (read << 8) | write
    if connect == -2:
        connect = 16383  # timeout sentinel, not a Winsock error
    if not (0 <= creation < 16384 and 0 <= connect < 16384):
        return 1
    return 0x30000000 | (creation << 14) | connect


if __name__ == "__main__":
    sys.exit(main())
