"""
Networking setup for inter-process communication.

ZMQ command channels use IPC (Unix domain sockets) instead of TCP loopback.
IPC skips the TCP/IP stack entirely — direct kernel buffer copy between
processes on the same machine. ~2–10 µs latency vs ~20–60 µs for TCP loopback.

Socket topology:
  ZMQ_CMD_SOCKET             — RTI binds (PULL),  all senders connect (PUSH)
  ZMQ_STATUS_SOCKET          — unused since 2026-11-22 (RTI's per-command "done" went to no reader; legacy/ only)
  ZMQ_EXEC_TRAJECTORY_SOCKET — RTI binds (PULL), command_executor planner connects (PUSH)
  ZMQ_EXEC_STATUS_SOCKET     — command_executor binds (PULL), RTI connects (PUSH)

UDP ports are unchanged — they serve external network communication.
"""

# comms_handler.py
import logging
import os
import zmq
import time
from multiprocessing import Queue
import socket
import json
import select

logger = logging.getLogger("rti.net")  # docs/logging.md "Logger names"


# =============================================================================
# Port map — two UDP flows, one ZMQ command channel
#
#  PC (src: 30011*) ──command──▶ Robot (dst: 30001)   ← robot listens here
#  Robot (src: 30022*) ─state──▶ PC   (dst: 30002)    ← PC listens here
#
#  * optional fixed ports — ephemeral ports work fine if not needed
# =============================================================================

GUI_PORT             = 8081   # NiceGUI web dashboard (local)

# --- UDP telemetry (one packet a tick, always running) ---
TELEMETRY_PORT        = 30003  # Destination port of the UDP telemetry
TELEMETRY_TCP_PORT    = 30004  # RTI listens: a recorder connects and gets every tick's packet (2026-11-26, P4)
SOURCE_PORT_BROADCAST = 30030  # Robot's fixed source port for telemetry sends

# Where the UDP telemetry goes when nothing says otherwise: THE ROBOT ITSELF. It is the fallback of system.xml's
# <telemetry destination> (config/xml_parser/system.py) and of broadcast_udp_telemetry(); the file ships the same value.
#   "127.0.0.1"       — nothing goes onto the network. A program on the robot reads the packets on port 30003; a PC
#       reads the recorder link (TCP 30004) or asks for the packets: robot.subscribe_telemetry() — they then go to
#       that PC while it is connected (command_executor, 2026-12-03) — or set_telemetry_destination("<address>").
#   one PC's address  — unicast: that PC only. A switch and a Wi-Fi router pass it like any other traffic.
#   "255.255.255.255" (TELEMETRY_BROADCAST, "broadcast") — every device on the network gets every packet. A Wi-Fi
#       router has to repeat each one at its SLOWEST rate (as a rule 1 Mbit/s on 2.4 GHz): at that rate 250 packets a
#       second of 424 bytes need more airtime than there is, and nothing else gets through. A subnet's own broadcast
#       address (192.168.0.255) and a multicast group are sent the same way — they are no lighter.
# NEVER make broadcast the default again. It was until 2026-12-03: with the binary packets of 2026-11-26 (424 bytes,
# the text ones were ~230) the stream took a 2.4 GHz network down whenever the robot was plugged in (the user: "this
# should never happen again"). test_telemetry_binary I holds the defaults; RTI.log warns when someone chooses it.
TELEMETRY_DESTINATION = "127.0.0.1"
TELEMETRY_BROADCAST   = "255.255.255.255"   # what "broadcast" means; a choice, never a default

# --- RTI mode UDP (robot ↔ external PC, only active in RTI mode) ---
RTI_RECV_BUF         = 2048   # >> the 101-byte command packet; see drain_rti_udp
RTI_PORT_RECEIVE     = 30001  # Robot binds here; PC sends commands to this port
RTI_PORT_SENDER      = 30002  # PC binds here; robot sends state packets to this port

SOURCE_PORT_RTI      = 30022  # Optional: robot's fixed source port for RTI state sends
                               #   (bind commented out in udp_socket_send_setup — use if
                               #    the PC needs a predictable source port for filtering)
EXPECTED_REMOTE_PORT = 30011  # Optional: only accept commands from this port on the PC
                               #   pass allowed_port=None to drain_rti_udp to disable

# --- SOFT_RTI TCP transport (optional; UDP stays the default) ---
# One connection carries BOTH directions: the PC's commands up, the robot's state packets
# down. The robot LISTENS and the PC dials in, mirroring the UDP convention where the robot
# binds and access control lives robot-side.
#
# Why offer TCP at all, when UDP is the right transport for real-time control: industrial
# streaming interfaces ship both (real-time over UDP, soft real-time over TCP), and a PC that already speaks TCP through a
# firewall should not have to open a second hole. What it costs is HEAD-OF-LINE BLOCKING —
# a lost packet stalls everything behind it until retransmission, so UDP's "one dropped
# setpoint" becomes TCP's "50 frozen ticks". That trade is the point of measuring both.
RTI_PORT_STREAM_TCP  = 30003  # Robot binds and listens here for the SOFT_RTI TCP stream
RTI_TCP_BACKLOG_MAX  = 262144 # bytes of unsent state before the link is declared failed
RTI_TCP_MAX_READS    = 64     # recv() calls per tick; bounds the drain so a flooding PC
                               #   cannot hold the RT loop inside it (see drain_rti_tcp)
RTI_UDP_MAX_READS    = 64     # recvfrom() calls per tick, the same bound for UDP (review S4, 2026-11-20): any
                               #   host sending to RTI_PORT_RECEIVE could hold the loop in an unbounded drain
RTI_OVERSIZE_LOG_S   = 10.0   # at most one "dropped an oversized datagram" line per this many seconds

# --- The camera server (camera_server.py, 2026-11-23, TODO/camera_plan.md) ---
# The gripper's camera, relayed as the camera sends it (MJPEG, never re-encoded). TCP on purpose: it slows itself down
# on a weak link where UDP video would keep flooding the link RTI's packets share; a slow client skips frames instead of
# queueing them. Measured 2026-11-23: no effect on the RTI link from the PC (api_tests/25 with and without video).
# ONE port, HTTP (2026-11-24, the user: like the Pi webcam servers): "/" a page, "/stream" every frame, "/preview" (the
# dashboard), "/snapshot.jpg", "/frames" every frame with communication/camera_protocol.py's header (programs).
CAMERA_PORT          = 30050

# --- Future / other ---
SIMULATOR_PORT       = 27890  # Reserved for simulator connection (not yet implemented)

# ZeroMQ IPC socket paths — Unix domain sockets, same-machine only.
# IPC avoids the TCP/IP stack, giving ~2–10 µs latency vs ~20–60 µs for tcp://localhost.
# The paths carry RCB_SHM_PREFIX as shared memory does (2026-11-18): tools/run_nets.py gives every net its own, so a
# net's commands can never reach the running robot's RTI (one did: test_command_fixes' jog section sent jog_set /
# jog_stop to the live RTI, which ignored them in IDLE). Unset — the robot, the simulator — the paths are as before.
_IPC_PREFIX = "".join(c for c in os.environ.get("RCB_SHM_PREFIX", "") if c.isalnum() or c in "_-")
ZMQ_CMD_SOCKET    = f"ipc:///tmp/{_IPC_PREFIX}robot_cmd"     # RTI receives commands on this (PULL/bind)
ZMQ_STATUS_SOCKET = f"ipc:///tmp/{_IPC_PREFIX}robot_status"  # unused since 2026-11-22 (legacy/ only)

# --- EXEC mode trajectory transport (Phase 3) ---
# Planner thread (in command_executor) PUSHes trajectory batches; RTI PULLs them
# non-blocking in the RT loop. RTI PUSHes checkpoint completions; command_executor PULLs.
ZMQ_EXEC_TRAJECTORY_SOCKET = f"ipc:///tmp/{_IPC_PREFIX}robot_exec_trajectory"  # planner→RTI batches (RTI PULL/bind)
ZMQ_EXEC_STATUS_SOCKET     = f"ipc:///tmp/{_IPC_PREFIX}robot_exec_status"      # RTI→executor checkpoints (executor PULL)

# You can also add other constants here later

# The core plan (RTI 3, the CAN path 2, everything else 0-1) lives in config/cpu_cores.py; RT_CPU_CORE is
# re-exported here for the modules that have always imported it from this one.
from config.cpu_cores import RT_CPU_CORE, GENERAL_CPU_CORES  # noqa: E402,F401


def background_zmq_context(ctx=None, cores=GENERAL_CPU_CORES):
    """A ZMQ context whose C++ I/O and reaper threads run at NORMAL priority, OFF the RT core (2026-10-01).

    RTI's main thread is SCHED_FIFO 99 on core 3 and every thread it starts inherits that, so each
    zmq.Context() put two more FIFO-99 threads on the RT core — where a busy one delays the loop (equal FIFO
    priority never preempts). They only move bytes between sockets and never hold the Python GIL, so normal
    priority on the other cores is safe for them. (The Python listener thread is deliberately LEFT on core 3 at
    FIFO 99: it does hold the GIL, and preempted on a busy core it would make the loop wait for the GIL.)

    Apply before the context's FIRST socket: libzmq starts its threads then. Priority 0 is set explicitly
    because SCHED_OTHER requires it (libzmq 4.3.5 copes with the inherited 99 too — tested 2026-10-01 — but
    this does not rely on it). Verified: without this the threads are FIFO on the parent's core; with it,
    SCHED_OTHER on every other core (test_rt_health.py)."""
    ctx = zmq.Context() if ctx is None else ctx
    ctx.set(zmq.THREAD_SCHED_POLICY, os.SCHED_OTHER)
    ctx.set(zmq.THREAD_PRIORITY, 0)
    for cpu in cores:                       # the general cores: off RTI's core AND the CAN core (2026-10-12)
        ctx.set(zmq.THREAD_AFFINITY_CPU_ADD, cpu)
    return ctx


# A burst of commands within one tick is normal: the RT loop takes ONE command per tick (RTI.py's
# command_queue.get_nowait()), so two commands 0.1 ms apart — clear_errors then set_mode:EXEC, every
# api_tests/45 run — wait in the queue by design. The old "Queue already has a command! This should NOT happen!"
# fired on exactly that (1 487 times in three days) and meant nothing. What would mean something is the queue
# growing past what a burst explains — the loop not draining it. So: warn once per excursion past this depth,
# with the depth in the text (2026-10-03).
COMMAND_QUEUE_WARN_DEPTH = 16        # 64 ms of backlog at 250 Hz


def enqueue_command(command_queue, msg, depth_state):
    """Put one received command on the RT loop's queue; `depth_state` is the listener's {"warned": bool}."""
    depth = command_queue.qsize()
    if depth >= COMMAND_QUEUE_WARN_DEPTH:
        if not depth_state["warned"]:
            logger.warning(f"{depth} commands waiting for the RT loop (it takes one per tick) — is it draining?")
            depth_state["warned"] = True
    elif depth_state["warned"]:
        depth_state["warned"] = False
    command_queue.put(msg)


def zmq_listener(command_queue: Queue):

    ctx = background_zmq_context()
    depth_state = {"warned": False}
    
    # Command Receiver (PULL) — bind to IPC socket; senders connect to the same path
    cmd_socket = ctx.socket(zmq.PULL)
    cmd_socket.bind(ZMQ_CMD_SOCKET)

    logger.info(f"ZMQ command listener bound to {ZMQ_CMD_SOCKET}")

    while True:
        try:
            # Non-blocking check or block with timeout to allow for clean exits
            msg = cmd_socket.recv_string()
            logger.info(f"Received: {msg}")

            enqueue_command(command_queue, msg, depth_state)
            
        except Exception as e:
            logger.error(f"Error in listener: {e}")
            time.sleep(0.1)


def zmq_answer_sender_setup():
    """RTI's answers to the executor's commands (2026-10-25): {"answer": token, "status": "ok" | "error", "code",
    "message"} PUSHed to ZMQ_EXEC_STATUS_SOCKET, where the executor's checkpoint listener PULLs — the path the EXEC
    handler's checkpoints already take, no new port or socket path. Off RTI's core (background_zmq_context); LINGER 0
    like the other PUSH sockets: an answer is worthless once RTI stops."""
    ctx = background_zmq_context()
    sock = ctx.socket(zmq.PUSH)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(ZMQ_EXEC_STATUS_SOCKET)
    return sock

def udp_socket_receive_setup():
    """Initialize and return the UDP receive socket (RTI commands from PC)."""
    RTI_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    RTI_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    RTI_socket.bind(('0.0.0.0', RTI_PORT_RECEIVE))
    # Non-blocking so drain_rti_udp() can use one recvfrom() per packet instead of a
    # select() + recvfrom() pair. Halves the syscalls on the RT hot path, and makes the
    # drain loop's correctness obvious from the code rather than dependent on select().
    RTI_socket.setblocking(False)
    return RTI_socket


# Alias used by RTI.py when imported from config.network_config
init_rti_receive_socket = udp_socket_receive_setup


# ---------------------------------------------------------------------------------------
# SOFT_RTI TCP transport
#
# THREE RULES, all of which exist because this runs inside a 4 ms RT tick:
#   1. Nothing blocks. Every socket is non-blocking and every call here returns immediately.
#   2. TCP_NODELAY is mandatory. Nagle coalesces small writes, and our command packet is 101
#      bytes — without it the stream picks up ~40 ms latency spikes.
#   3. TCP is a BYTE STREAM, not messages. A read can return half a packet or three and a
#      half, so the partial tail must survive to the next tick. That is what `buf` is for.
# ---------------------------------------------------------------------------------------

def init_rti_tcp_listener(port=None):
    """Robot-side listening socket for the SOFT_RTI TCP transport. Cheap; safe at startup.

    `port` is injectable so the offline tests can bind an ephemeral port (0) instead of the
    real one. Without that they could only pass while the runtime was DOWN -- RTI holds
    RTI_PORT_STREAM_TCP from startup -- and a test that only runs when the robot is off is a
    test nobody runs.
    """
    lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lsock.bind(('0.0.0.0', RTI_PORT_STREAM_TCP if port is None else port))
    # Backlog > 1 because this port gets probed: a reachability check, a port scan, a PC
    # that dials before pairing. Each such connection waits in this queue, and with a
    # backlog of 1 two of them wedged the port until RTI restarted — `ss` showed
    # `LISTEN Recv-Q 2 Send-Q 1` and every further connect timed out. The backlog alone is
    # not the fix (see drain_rti_tcp_backlog); it is the margin.
    lsock.listen(8)
    lsock.setblocking(False)
    return lsock


def drain_rti_tcp_backlog(lsock, limit=8):
    """Accept and immediately CLOSE anything waiting, when no stream is wanted.

    The listener is bound from startup, but RTI only accepts while a PC is paired AND the
    transport is tcp. Everything arriving outside that window — a reachability probe, a port
    scan, a PC that dials early — otherwise sits in the accept queue forever, and once the
    queue fills the port stops answering entirely. That is a wedged stream port from a
    handful of harmless TCP connects, which is both a real failure mode for the off-robot
    test suite and a trivial denial of service.

    Returns how many were reaped. Non-blocking; costs one failed syscall on an idle tick.
    """
    n = 0
    while n < limit:
        try:
            conn, _addr = lsock.accept()
        except (BlockingIOError, InterruptedError):
            break
        except OSError:
            break
        try:
            conn.close()
        except OSError:
            pass
        n += 1
    return n


def accept_rti_tcp(lsock, allowed_ip):
    """Non-blocking accept. Returns (conn, addr), or (None, None) if nobody is waiting.

    `allowed_ip` is the PC already paired over the executor's TCP channel — a connection
    from anywhere else is closed immediately rather than served, so the stream port cannot
    become a second, unauthenticated way to drive the arm.
    """
    try:
        conn, addr = lsock.accept()
    except (BlockingIOError, InterruptedError):
        return None, None
    except OSError:
        return None, None
    if allowed_ip is not None and addr[0] != allowed_ip:
        try:
            conn.close()
        except OSError:
            pass
        return None, None
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    # Reap half-open sockets. A PC that closes politely sends a FIN and we see it at once;
    # one whose cable is pulled or whose machine dies sends nothing, and without keepalive
    # the socket would sit open forever. Linux defaults to 2 hours idle, which is useless
    # here, so probe aggressively: ~3 s to notice. This is hygiene, NOT the safety path —
    # the handler's command timeout is what stops the arm, and it fires long before this.
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for opt, val in (("TCP_KEEPIDLE", 1), ("TCP_KEEPINTVL", 1), ("TCP_KEEPCNT", 3)):
        if hasattr(socket, opt):
            conn.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), val)
    conn.setblocking(False)
    return conn, addr


def drain_rti_tcp(conn, buf, frame_size):
    """Drain the stream into `buf` and return (newest_complete_frame, frames_this_tick).

    Mirrors drain_rti_udp's contract, including the count: only the newest setpoint can be
    applied, so a PC sending faster than the loop ticks has the rest discarded, and the count
    is what makes that visible instead of silent.

    `buf` is a bytearray MUTATED IN PLACE so the partial tail survives to the next tick
    without allocating. Returns (None, -1) if the peer closed or the socket died — TCP gives
    us a real disconnect signal, which UDP never can, and the caller should treat it as an
    immediate link loss rather than waiting for the command timeout.
    """
    # BOUNDED, not drain-until-empty. CLAUDE.md records `flush_rx()` live-locking because it
    # drained until the source went quiet and a busy bus never does — 0 flashes in 56 minutes,
    # no error, no timeout. A PC streaming flat out is the same shape of hazard: the socket
    # stays readable and the loop keeps finding data. The cap costs nothing in normal use
    # (one or two reads per tick) and turns a stall into a tick of latency.
    reads = 0
    while reads < RTI_TCP_MAX_READS:
        try:
            chunk = conn.recv(RTI_RECV_BUF)
        except (BlockingIOError, InterruptedError):
            break                    # socket drained — the normal exit
        except OSError:
            return None, -1
        if not chunk:
            return None, -1          # orderly close by the peer
        buf.extend(chunk)
        reads += 1
    whole = len(buf) // frame_size
    if whole == 0:
        return None, 0
    end = whole * frame_size
    latest = bytes(buf[end - frame_size:end])
    del buf[:end]                    # keep only the partial tail
    return latest, whole


def send_rti_tcp(conn, out, payload):
    """Queue one length-prefixed state packet and flush whatever the socket will take.

    Returns True if the link is healthy, False if it has failed and should be dropped.

    NEVER blocks and never partially frames. State packets are variable length (the recipe
    decides), so each is prefixed with a 4-byte big-endian length — unlike the command
    packet, which is a fixed 101 bytes and needs no prefix.

    BACKPRESSURE. If the PC stops reading, TCP stops accepting writes and `out` grows. Rather
    than dropping bytes — which would desynchronise the framing and corrupt every packet
    after it — the backlog is capped and the link is declared FAILED past RTI_TCP_BACKLOG_MAX
    (~256 KB, several seconds of state). A PC that far behind has already lost real-time
    control; saying so beats pretending the link is fine while its view of the robot silently
    ages.
    """
    out.extend(len(payload).to_bytes(4, "big"))
    out.extend(payload)
    while out:
        try:
            sent = conn.send(out)
        except (BlockingIOError, InterruptedError):
            break                    # socket full; the rest waits for the next tick
        except OSError:
            return False
        if sent <= 0:
            break
        del out[:sent]
    return len(out) <= RTI_TCP_BACKLOG_MAX


def udp_socket_send_setup():

    # --- RTI socket send---
    RTI_socket_sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # RTI_socket_sender.bind((sender_ip, source_port))  # Bind to the fixed (LOCAL) send port and IP, otherwise it uses ephemeral port (ie it is autoassigned)


    # --- Telemetry socket (the UDP telemetry) ---
    telemetry_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # SO_BROADCAST is required when the destination is 255.255.255.255 (someone's own choice, never the default).
    # It is harmless when sending unicast — the socket still works normally.
    telemetry_socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    telemetry_socket.bind(('0.0.0.0', SOURCE_PORT_BROADCAST))

    # NON-BLOCKING, both (review S4, 2026-11-20): RTI sends on them inside its tick. A blocking UDP send waits when the
    # socket's send buffer is full (a slow Wi-Fi link), holding the loop; non-blocking, that tick's packet is dropped
    # instead (BlockingIOError, an OSError: the senders already catch it). A state packet is worthless a tick late.
    RTI_socket_sender.setblocking(False)
    telemetry_socket.setblocking(False)

    return RTI_socket_sender, telemetry_socket


_oversize_logged_at = -RTI_OVERSIZE_LOG_S   # drain_rti_udp's rate limit for its oversize warning (review S4)
_oversize_dropped = 0


def drain_rti_udp(sock, allowed_ip, allowed_port):
    """
    Drain all pending UDP packets from the RTI receive socket.
    Returns the latest valid data payload (bytes) from the allowed sender,
    or None if no valid packet was received this cycle.

    Args:
        sock:          Bound UDP receive socket (non-blocking via select).
        allowed_ip:    IP address string of the allowed remote sender.
                       None disables the IP check (accept any sender).
        allowed_port:  Port number of the allowed remote sender.
                       None disables the port check (accept any source port).

    A None filter means "don't check this field". This matters because UDP source
    ports are ephemeral unless the sender explicitly binds one, so the port check
    has to be opt-in — before 2026-08-01 the comparison was `addr[1] == allowed_port`,
    which silently rejected EVERY packet when None was passed (the documented way to
    disable it). See TODO/RTI_mode_plan.md §2.1 / §9.1.

    Returns:
        (bytes | None, int): the most recent VALID packet, and how many packets were pulled
        off the socket this tick. The count is what makes over-rate visible: only the newest
        setpoint can be applied, so a PC sending faster than the loop ticks has the rest
        silently discarded — success rate still reads 100%, misses still read 0, and half the
        operator's control effort vanishes with nothing to show it. Callers that only want
        the data can ignore the second element.

    BOUNDED (review S4, 2026-11-20): at most RTI_UDP_MAX_READS packets a tick, like drain_rti_tcp. It read until the
    socket was empty, and the sender is filtered only AFTER a read (UDP cannot refuse one before), so any host
    sending to this port held the loop in here — one syscall per packet. Past the bound the rest waits for the next
    tick (the kernel's receive buffer caps how far behind that can get; normal use is one or two packets a tick).
    """
    global _oversize_logged_at, _oversize_dropped
    latest_data = None
    received = 0          # every packet pulled off the socket, accepted or not
    while received < RTI_UDP_MAX_READS:
        try:
            # RECV_BUF is far larger than the 101-byte command packet on purpose. UDP
            # truncates SILENTLY: a datagram bigger than the buffer loses its tail with no
            # error, and the symptom would be "commands mysteriously rejected" rather than
            # anything pointing at the buffer. Oversize is flagged below instead.
            data, addr = sock.recvfrom(RTI_RECV_BUF)
        except BlockingIOError:
            break                     # socket drained — the normal exit
        except (InterruptedError, KeyboardInterrupt):
            break
        except OSError:
            break                     # never let a transient socket error kill the RT loop

        received += 1
        if len(data) >= RTI_RECV_BUF:
            # Cannot distinguish "exactly buffer-sized" from "truncated", so treat both as
            # suspect rather than feeding a possibly-headless packet to the unpacker.
            # Logged at most once per RTI_OVERSIZE_LOG_S with a count (review S4): a flood of them was a line each.
            _oversize_dropped += 1
            now = time.monotonic()
            if now - _oversize_logged_at >= RTI_OVERSIZE_LOG_S:
                logger.warning("dropped %d datagram(s) at or over the %d-byte receive buffer (the last was %d bytes) — "
                               "they may be truncated", _oversize_dropped, RTI_RECV_BUF, len(data))
                _oversize_logged_at = now
                _oversize_dropped = 0
            continue
        if ((allowed_ip is None or addr[0] == allowed_ip) and
                (allowed_port is None or addr[1] == allowed_port)):
            latest_data = data
        # Packets from other senders are dropped but still counted: they consumed link
        # bandwidth and their existence is worth seeing.
    return latest_data, received


TELEMETRY_FORMATS = ("text", "binary")   # RTI's packet formats (TELEMETRY_FORMAT 1 and 2, 2026-11-26)


def parse_telemetry_destination(text) -> str:
    """Where the UDP telemetry goes, from system.xml or set_telemetry_destination (2026-11-26): an IPv4 address
    (127.0.0.1 = the robot itself, the default), or "broadcast" for 255.255.255.255 (every device on the network: see
    telemetry_reaches_every_device). Raises ValueError for anything else (a host name, 0.0.0.0, IPv6) — RTI sends with
    a plain sendto and never resolves names inside its tick."""
    import ipaddress
    text = str(text).strip()
    if text.lower() == "broadcast":
        return TELEMETRY_BROADCAST
    try:
        addr = ipaddress.IPv4Address(text)
    except ValueError:
        raise ValueError(f"{text!r} is not an IPv4 address (or \"broadcast\")") from None
    if addr.is_unspecified:
        raise ValueError("0.0.0.0 is no destination")
    return str(addr)


def telemetry_reaches_every_device(dest: str) -> bool:
    """True when the network delivers a packet for `dest` (an address parse_telemetry_destination returned) to EVERY
    device on it: 255.255.255.255, a multicast group, or a subnet's own broadcast address (192.168.0.255 on a /24).

    Why it matters (2026-12-03): a Wi-Fi router repeats such packets at its slowest rate, and RTI's one packet a tick
    filled a 2.4 GHz channel completely. RTI warns in its log for a destination this says True for (at its start and at
    set_telemetry_destination) — a cold path: this opens a socket, never call it every tick.

    A subnet's broadcast address depends on this machine's interfaces, so the kernel is asked: connecting a UDP socket
    that may not broadcast to one is refused (EACCES). connect() on UDP sends nothing."""
    import ipaddress
    if dest == TELEMETRY_BROADCAST or ipaddress.IPv4Address(dest).is_multicast:
        return True
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect((dest, TELEMETRY_PORT))
        return False
    except PermissionError:
        return True
    except OSError:              # no route to it: nothing would be sent at all
        return False
    finally:
        probe.close()


# What RTI (at its start) and command_executor (at set_telemetry_destination) log for such a destination; %s = it.
TELEMETRY_REACH_WARNING = ("telemetry destination %s reaches EVERY device on the network, one packet a tick: a Wi-Fi "
                           "router repeats each one at its slowest rate, which can take a 2.4 GHz network down. Send "
                           "it to one PC's address instead (robot.set_telemetry_destination, system.xml <telemetry "
                           "destination>)")


def broadcast_udp_telemetry(sock, data, dest=None):
    """
    Sends telemetry data to `dest` ((host, port)), by default TELEMETRY_DESTINATION:TELEMETRY_PORT.

    'data' can be bytes (RTI's packet, text or binary: sent as it is), a string, number, or dictionary.

    RTI passes the destination of system.xml's <telemetry destination=...>, which set_telemetry_destination changes
    while it runs (2026-11-26): the robot itself (the default), one PC's address, or broadcast (255.255.255.255 — it
    can take a Wi-Fi network down, see TELEMETRY_DESTINATION above).
    """
    try:
        if isinstance(data, (bytes, bytearray, memoryview)):
            msg = data
        elif isinstance(data, (dict, list)):              # Convert dict to JSON string if necessary
            msg = json.dumps(data).encode()
        else:
            msg = str(data).encode()

        sock.sendto(msg, dest if dest is not None else (TELEMETRY_DESTINATION, TELEMETRY_PORT))
    except Exception:
        # Avoid heavy printing in the real-time loop; consider logging instead
        pass


# PEP8 renames 2026-10-03: the old spellings stay importable for one release (external scripts).
UDP_socket_receive_setup = udp_socket_receive_setup
UDP_socket_send_setup = udp_socket_send_setup
broadcast_UDP_telemetry = broadcast_udp_telemetry
