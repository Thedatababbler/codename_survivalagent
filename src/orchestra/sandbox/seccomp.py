"""System-call filter and its supervisor for the isolation mode ``landlock_seccomp`` (user decision 2026-12-02).

Where the driver is not root and no other account can be had, agent and driver are the same user, and the kernel's
ownership checks protect nothing. This module adds, on top of the Landlock rules and the network guard:

- ``no_new_privs`` and a seccomp filter on the agent process and every process it starts (a filter is inherited and
  cannot be removed);
- the calls of the filter's list are not carried out blindly refused: they are handed to a *supervisor* (the
  launcher's parent process, outside the filter) which decides, answers with a permission error (the calling
  process is not killed), and writes every refusal to a log. So a refusal is on record whatever program made the
  call, a statically linked one included.

What is refused (x86-64):

    permissions and ownership   chmod fchmod fchmodat fchmodat2 chown fchown lchown fchownat, and the extended
                                attributes that carry ACLs (setxattr ... removexattr) -- everywhere, the agent's own
                                directory included (a filter cannot tell paths apart)
    signals                     kill tkill tgkill to a process outside the agent's own session; kill(-1);
                                rt_sigqueueinfo rt_tgsigqueueinfo pidfd_send_signal pidfd_open pidfd_getfd always.
                                The agent runs in a session of its own and ``setsid`` is refused, so "its own
                                session" is exactly the processes it started
    sockets                     every socket that is not TCP over IPv4/IPv6 or a unix *stream* socket: UDP, raw,
                                netlink, packet, unix datagram (socket and socketpair alike)
    connect, sendto             looked at by the supervisor: an address that is not an allowed loopback TCP port is
                                refused and logged (Landlock refuses TCP in the kernel either way). A unix-socket
                                address is always refused -- the user's agents, buses and loggers listen on those and
                                nothing else keeps a same-user process from them -- so a unix socket serves only
                                between the agent's own processes (socketpair, inheritance, accept). Unix datagram
                                sockets do not exist here, so nothing can be sent to an address without connect.
                                The name-service cache every libc program tries first is refused without a log line
    other processes             ptrace process_vm_readv process_vm_writev kcmp; prlimit64 on another process;
                                setpriority sched_setaffinity sched_setscheduler sched_setattr ioprio_set on any
    namespaces and mounts       unshare setns mount umount2 pivot_root chroot open_tree move_mount fsopen fsconfig
                                fsmount fspick mount_setattr; clone with a namespace flag; clone3 answers "not
                                implemented" (its flags are behind a pointer), which makes libc use clone
    kernel interfaces           keyctl add_key request_key bpf perf_event_open userfaultfd io_uring_* init_module
                                finit_module delete_module kexec_load kexec_file_load reboot swapon swapoff
                                acct quotactl syslog
    shared IPC of the user      shmget shmat shmctl semget semop semctl semtimedop msgget msgsnd msgrcv msgctl
                                mq_open mq_unlink

Not x86-64 (another architecture's numbers, the x32 numbers): refused.

If the supervisor is gone, the kernel answers every handed-over call with an error: the filter fails closed.
"""

from __future__ import annotations

import array
import ctypes
import errno
import fcntl
import json
import os
import select
import signal
import socket
import struct
import time
from typing import Any

MODE = "landlock_seccomp"

_NR = {
    "chmod": 90, "fchmod": 91, "chown": 92, "fchown": 93, "lchown": 94, "fchownat": 260, "fchmodat": 268, "fchmodat2": 452,
    "setxattr": 188, "lsetxattr": 189, "fsetxattr": 190, "removexattr": 197, "lremovexattr": 198, "fremovexattr": 199,
    "kill": 62, "tkill": 200, "tgkill": 234, "rt_sigqueueinfo": 129, "rt_tgsigqueueinfo": 297, "pidfd_send_signal": 424,
    "pidfd_open": 434, "pidfd_getfd": 438, "setsid": 112,
    "socket": 41, "connect": 42, "socketpair": 53,
    "ptrace": 101, "process_vm_readv": 310, "process_vm_writev": 311, "kcmp": 312, "process_madvise": 440,
    "setpriority": 141, "sched_setaffinity": 203, "sched_setscheduler": 144, "sched_setparam": 142, "sched_setattr": 314, "ioprio_set": 251,
    "unshare": 272, "setns": 308, "mount": 165, "umount2": 166, "pivot_root": 155, "chroot": 161, "open_tree": 428,
    "move_mount": 429, "fsopen": 430, "fsconfig": 431, "fsmount": 432, "fspick": 433, "mount_setattr": 442,
    "keyctl": 250, "add_key": 248, "request_key": 249, "bpf": 321, "perf_event_open": 298, "userfaultfd": 323,
    "io_uring_setup": 425, "io_uring_enter": 426, "io_uring_register": 427,
    "init_module": 175, "finit_module": 313, "delete_module": 176, "kexec_load": 246, "kexec_file_load": 320, "reboot": 169,
    "swapon": 167, "swapoff": 168, "acct": 163, "quotactl": 179, "syslog": 103,
    "shmget": 29, "shmat": 30, "shmctl": 31, "semget": 64, "semop": 65, "semctl": 66, "semtimedop": 220,
    "msgget": 68, "msgsnd": 69, "msgrcv": 70, "msgctl": 71, "mq_open": 240, "mq_unlink": 241,
}
_CLONE, _CLONE3, _PRLIMIT64, _SENDTO = 56, 435, 302, 44
NAME = {v: k for k, v in _NR.items()} | {_CLONE: "clone", _PRLIMIT64: "prlimit64", _SENDTO: "sendto"}
QUIET_UNIX = ("/var/run/nscd/socket", "/run/nscd/socket")     # libc's name-service cache: refused, not worth a log line
PERMISSION = ("chmod", "fchmod", "chown", "fchown", "lchown", "fchownat", "fchmodat", "fchmodat2", "setxattr", "lsetxattr", "fsetxattr",
              "removexattr", "lremovexattr", "fremovexattr")
_CLONE_NS = 0x00020000 | 0x02000000 | 0x04000000 | 0x08000000 | 0x10000000 | 0x20000000 | 0x40000000 | 0x00000080

_ARCH_X86_64 = 0xC000003E
_RET_ALLOW, _RET_ERRNO, _RET_NOTIF = 0x7FFF0000, 0x00050000, 0x7FC00000
_LD, _JEQ, _JGE, _JSET, _RET = 0x20, 0x15, 0x35, 0x45, 0x06          # BPF_LD|W|ABS, BPF_JMP|JEQ|K, |JGE|K, |JSET|K, BPF_RET|K
_SYS_SECCOMP, _SET_MODE_FILTER, _FLAG_NEW_LISTENER = 317, 1, 1 << 3
_PR_SET_NO_NEW_PRIVS, _PR_SET_PDEATHSIG = 38, 1
_NOTIF_RECV, _NOTIF_SEND = 0xC0502100, 0xC0182101
_FLAG_CONTINUE = 1
_libc = ctypes.CDLL(None, use_errno=True)


class SeccompError(OSError):
    pass


def program() -> bytes:
    """The filter: one decision per system call, by number (and for clone and prlimit64 by one argument)."""
    ins: list[tuple[int, int, int, int]] = [
        (_LD, 0, 0, 4), (_JEQ, 1, 0, _ARCH_X86_64), (_RET, 0, 0, _RET_ERRNO | errno.EPERM),
        (_LD, 0, 0, 0), (_JGE, 0, 1, 0x40000000), (_RET, 0, 0, _RET_ERRNO | errno.EPERM),
        (_JEQ, 0, 1, _CLONE3), (_RET, 0, 0, _RET_ERRNO | errno.ENOSYS),
        (_JEQ, 0, 4, _CLONE), (_LD, 0, 0, 16), (_JSET, 0, 1, _CLONE_NS), (_RET, 0, 0, _RET_NOTIF), (_RET, 0, 0, _RET_ALLOW),
        (_JEQ, 0, 4, _PRLIMIT64), (_LD, 0, 0, 16), (_JEQ, 0, 1, 0), (_RET, 0, 0, _RET_ALLOW), (_RET, 0, 0, _RET_NOTIF),
        # sendto: only with a destination address (argument 5, a pointer: both halves zero = none)
        (_JEQ, 0, 6, _SENDTO), (_LD, 0, 0, 16 + 8 * 4), (_JEQ, 0, 3, 0), (_LD, 0, 0, 20 + 8 * 4), (_JEQ, 0, 1, 0),
        (_RET, 0, 0, _RET_ALLOW), (_RET, 0, 0, _RET_NOTIF),
    ]
    for nr in sorted(_NR.values()):
        ins += [(_JEQ, 0, 1, nr), (_RET, 0, 0, _RET_NOTIF)]
    ins.append((_RET, 0, 0, _RET_ALLOW))
    return b"".join(struct.pack("HBBI", *i) for i in ins)


class _Prog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def available() -> str:
    """'' when a filter with a supervisor can be installed here, else why not (asked in a child process)."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            install()
            os.write(w, b"ok")
        except BaseException as e:  # noqa: BLE001
            os.write(w, f"{type(e).__name__}: {e}".encode()[:200])
        os._exit(0)
    os.close(w)
    out = os.read(r, 300).decode()
    os.close(r)
    os.waitpid(pid, 0)
    return "" if out == "ok" else (out or "the filter could not be installed")


def install() -> int:
    """``no_new_privs`` and the filter on the calling process; returns the supervisor's descriptor."""
    if _libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise SeccompError(ctypes.get_errno(), "prctl(NO_NEW_PRIVS)")
    code = program()
    buf = ctypes.create_string_buffer(code, len(code))
    prog = _Prog(len=len(code) // 8, filter=ctypes.addressof(buf))
    fd = _libc.syscall(_SYS_SECCOMP, _SET_MODE_FILTER, _FLAG_NEW_LISTENER, ctypes.byref(prog))
    if fd < 0:
        raise SeccompError(ctypes.get_errno(), "seccomp(SET_MODE_FILTER, NEW_LISTENER)")
    return int(fd)


# ---------------------------------------------------------------------------------------------- the supervisor

def _stat(pid: int) -> tuple[int, int] | None:
    """(parent pid, session id) of a process, or None when it is gone."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            rest = fh.read().rsplit(b")", 1)[1].split()
        return int(rest[1]), int(rest[3])
    except (OSError, IndexError, ValueError):
        return None


def _tgid(tid: int) -> int:
    try:
        with open(f"/proc/{tid}/status", "rb") as fh:
            for line in fh:
                if line.startswith(b"Tgid:"):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return tid


def _session_members(sid: int) -> list[int]:
    out = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            st = _stat(int(name))
            if st and st[1] == sid:
                out.append(int(name))
    return out


def _sockaddr(pid: int, ptr: int, length: int) -> dict[str, Any] | None:
    try:
        with open(f"/proc/{pid}/mem", "rb", buffering=0) as fh:
            fh.seek(ptr)
            raw = fh.read(max(2, min(int(length), 28)))
    except (OSError, ValueError, OverflowError):
        return None
    if len(raw) < 2:
        return None
    family = struct.unpack("H", raw[:2])[0]
    if family == socket.AF_INET and len(raw) >= 8:
        return {"family": "inet", "port": struct.unpack("!H", raw[2:4])[0], "address": socket.inet_ntop(socket.AF_INET, raw[4:8])}
    if family == socket.AF_INET6 and len(raw) >= 24:
        return {"family": "inet6", "port": struct.unpack("!H", raw[2:4])[0], "address": socket.inet_ntop(socket.AF_INET6, raw[8:24])}
    if family == socket.AF_UNIX:
        try:
            with open(f"/proc/{pid}/mem", "rb", buffering=0) as fh:
                fh.seek(ptr + 2)
                path = fh.read(max(0, min(int(length) - 2, 108)))
        except (OSError, ValueError, OverflowError):
            path = b""
        name = ("@" + path[1:].split(b"\0")[0].decode(errors="replace")) if path[:1] == b"\0" else path.split(b"\0")[0].decode(errors="replace")
        return {"family": "unix", "path": name}
    return {"family": str(family)}


def _loopback(addr: str) -> bool:
    return addr.startswith("127.") or addr == "::1" or addr.startswith("::ffff:127.")


def _s32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x & 0x80000000 else x


def decide(nr: int, args: tuple[int, ...], pid: int, sid: int, ports: set[int]) -> tuple[int, dict[str, Any] | None]:
    """(0 to let the call go on, or the error number to answer with; what to log or None)."""
    name = NAME.get(nr, str(nr))
    if name == "socket":
        domain, kind = _s32(args[0]), _s32(args[1]) & 0xF
        if (domain == socket.AF_UNIX and kind in (socket.SOCK_STREAM, socket.SOCK_SEQPACKET)) or (
                domain in (socket.AF_INET, socket.AF_INET6) and kind == socket.SOCK_STREAM):
            return 0, None
        return errno.EPERM, {"domain": domain, "type": kind}
    if name == "socketpair":
        domain, kind = _s32(args[0]), _s32(args[1]) & 0xF
        if domain == socket.AF_UNIX and kind in (socket.SOCK_STREAM, socket.SOCK_SEQPACKET):
            return 0, None
        return errno.EPERM, {"domain": domain, "type": kind}
    if name in ("connect", "sendto"):
        where = (args[1], args[2]) if name == "connect" else (args[4], args[5])
        sa = _sockaddr(pid, where[0], where[1])
        if sa is None:
            return (0, None) if name == "connect" else (errno.EACCES, {"address": "unreadable"})   # TCP: Landlock decides in the kernel
        if sa.get("family") in ("inet", "inet6") and _loopback(sa["address"]) and sa["port"] in ports:
            return 0, None
        if sa.get("family") == "unix" and sa.get("path") in QUIET_UNIX:
            return errno.EACCES, None
        return errno.EACCES, sa
    if name in ("kill", "tkill", "tgkill"):
        target, sig = _s32(args[0]), _s32(args[2] if name == "tgkill" else args[1])
        if name == "kill" and target == 0:
            return 0, None                              # its own process group
        if name == "kill" and target == -1:
            return errno.EPERM, {"target": -1, "signal": sig}
        st = _stat(_tgid(abs(target)) if name == "tkill" else abs(target))
        if st is not None and st[1] == sid:
            return 0, None
        return errno.EPERM, {"target": target, "signal": sig}
    return errno.EPERM, ({"flags": hex(args[0] & 0xFFFFFFFF)} if name == "clone" else {"target": _s32(args[0])} if name == "prlimit64" else {})


def supervise(listener: int, child: int, log_path: str, ports: set[int]) -> int:
    """Answer the handed-over calls of the child's whole tree until none of it is left; returns the child's exit
    code. On SIGTERM / SIGINT the processes of the child's session are killed by their process ids."""
    sid = child                                       # the child made itself a session leader
    log = open(log_path, "a", encoding="utf-8") if log_path else None
    notif, resp = bytearray(80), bytearray(24)
    status: int | None = None

    def stop(signum: int, frame: Any) -> None:
        for p in _session_members(sid):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, stop)
    poller = select.poll()
    poller.register(listener, select.POLLIN | select.POLLHUP | select.POLLERR)
    while True:
        try:
            events = poller.poll(1000)
        except InterruptedError:
            continue
        if status is None:
            try:
                done, st = os.waitpid(child, os.WNOHANG)
                if done == child:
                    status = st
            except ChildProcessError:
                status = 0
        if any(ev & (select.POLLHUP | select.POLLERR) for _, ev in events) and not any(ev & select.POLLIN for _, ev in events):
            break                                       # no process is left under the filter
        if not events:
            if status is not None and not _session_members(sid):
                break
            continue
        notif[:] = bytes(80)
        try:
            fcntl.ioctl(listener, _NOTIF_RECV, notif)
        except OSError as e:
            if e.errno in (errno.ENOENT, errno.EINTR):   # the caller was killed while waiting
                continue
            break
        nid, pid, _flags, nr, _arch, _ip = struct.unpack_from("QIIiIQ", notif, 0)
        args = struct.unpack_from("6Q", notif, 32)
        err, info = decide(nr, args, pid, sid, ports)
        if info is not None and log is not None:
            log.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": pid, "syscall": NAME.get(nr, str(nr)),
                                  "answer": errno.errorcode.get(err, str(err)), **info}) + "\n")
            log.flush()
        struct.pack_into("QqiI", resp, 0, nid, 0, -err, _FLAG_CONTINUE if err == 0 else 0)
        try:
            fcntl.ioctl(listener, _NOTIF_SEND, resp)
        except OSError:
            pass                                        # the caller is gone
    if status is None:
        try:
            _, status = os.waitpid(child, 0)
        except ChildProcessError:
            status = 0
    if log is not None:
        log.close()
    code = os.waitstatus_to_exitcode(status)
    return 128 - code if code < 0 else code          # ended by a signal: 128 + its number, as a shell reports it


def run(cmd: list[str], confine: Any, log_path: str, ports: set[int]) -> int:
    """Fork; the child becomes a session leader, confines itself with ``confine()`` (the Landlock rules), installs
    the filter, hands the supervisor's descriptor to the parent and executes ``cmd``. The parent supervises.
    Returns the command's exit code (126 when the child could not be confined: nothing was run)."""
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    child = os.fork()
    if child == 0:
        try:
            a.close()
            os.setsid()
            _libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
            why = confine()
            if why:
                b.sendmsg([why.encode()[:400]])
                os._exit(126)
            fd = install()
            b.sendmsg([b"ok"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [fd]))])
            os.close(fd)
            b.close()
            os.execvp(cmd[0], cmd)
        except BaseException as e:  # noqa: BLE001
            try:
                b.sendmsg([f"{type(e).__name__}: {e}".encode()[:400]])
            except OSError:
                pass
        os._exit(127)
    b.close()
    msg, anc, _, _ = a.recvmsg(512, socket.CMSG_LEN(struct.calcsize("i")))
    a.close()
    fds = array.array("i")
    for level, kind, data in anc:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            fds.frombytes(data[:len(data) - (len(data) % fds.itemsize)])
    if msg != b"ok" or not fds:
        os.waitpid(child, 0)
        import sys

        print(f"adamas-sandbox: refusing to run unconfined: {msg.decode(errors='replace') or 'the filter was not installed'}", file=sys.stderr)
        return 126
    return supervise(fds[0], child, log_path, ports)
