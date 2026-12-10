"""In-container execution wrapper for exact timing, process-group timeout, and output caps."""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import signal
import subprocess
import sys
import time

MAX_CAPTURE_BYTES = 262_144  # 256 KiB cap per stream


def _truncate(data: bytes) -> str:
    if len(data) <= MAX_CAPTURE_BYTES:
        return data.decode("utf-8", errors="replace")
    prefix = data[:MAX_CAPTURE_BYTES].decode("utf-8", errors="replace")
    return f"{prefix}\n... [truncated {len(data) - MAX_CAPTURE_BYTES} bytes]"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout-ms", type=int, required=True)
    parser.add_argument("--stdin-file", type=str, default=None)
    parser.add_argument("--stdin-b64", type=str, default=None)
    parser.add_argument("--cleanup-stdin", action="store_true")
    parser.add_argument("--cwd", type=str, default="/work")
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print(
            json.dumps(
                {
                    "exit_code": 2,
                    "stdout": "",
                    "stderr": "No command specified",
                    "elapsed_ms": 0.0,
                    "timed_out": False,
                }
            )
        )
        return 0

    stdin_bytes = b""
    if args.stdin_b64 is not None:
        stdin_bytes = base64.b64decode(args.stdin_b64)
    elif args.stdin_file:
        with open(args.stdin_file, "rb") as f:
            stdin_bytes = f.read()
        if args.cleanup_stdin:
            with contextlib.suppress(OSError):
                os.remove(args.stdin_file)

    timeout_sec = max(0.05, args.timeout_ms / 1000.0)
    timed_out = False
    stdout_bytes = b""
    stderr_bytes = b""
    exit_code = 0

    start_ns = time.perf_counter_ns()
    proc = subprocess.Popen(
        cmd,
        cwd=args.cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout_bytes, stderr_bytes = proc.communicate(input=stdin_bytes, timeout=timeout_sec)
        exit_code = int(proc.returncode if proc.returncode is not None else 0)
    except subprocess.TimeoutExpired:
        timed_out = True
        exit_code = 124
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        try:
            stdout_bytes, stderr_bytes = proc.communicate(timeout=1.0)
        except Exception:
            stdout_bytes = stdout_bytes or b""
            stderr_bytes = stderr_bytes or b""

    elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

    payload = {
        "exit_code": exit_code,
        "stdout": _truncate(stdout_bytes),
        "stderr": _truncate(stderr_bytes),
        "elapsed_ms": round(elapsed_ms, 3),
        "timed_out": timed_out,
    }
    sys.stdout.write(json.dumps(payload))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
