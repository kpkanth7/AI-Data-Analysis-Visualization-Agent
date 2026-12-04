"""Trusted scan and bounded transport for the opt-in local Linux parser."""

import os
import re
import selectors
import shutil
import socket
import struct
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic
from uuid import uuid4

from core.comparison import ComparisonError
from scripts.inspect_upload import UPLOAD_ARTIFACTS


MAX_SIGNATURE_AGE_DAYS = 3
_BLOCK = 64 * 1024
_SCAN_UNAVAILABLE = "Upload scanning is unavailable. Try again when the scanner is ready."
_PARSER_UNAVAILABLE = "The isolated upload parser is unavailable. Please retry."


def _remaining(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _scanner_reply(connection: socket.socket, deadline: float) -> bytes:
    answer = bytearray()
    while len(answer) < 1024:
        connection.settimeout(_remaining(deadline))
        chunk = connection.recv(1024 - len(answer))
        if not chunk:
            break
        before, terminator, _ = chunk.partition(b"\x00")
        answer.extend(before)
        if terminator:
            return bytes(answer)
    raise ValueError("Invalid scanner reply")


def _scan(scanner: Path, source: Path) -> None:
    deadline = monotonic() + 25
    try:
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(_remaining(deadline))
            connection.connect(str(scanner))
            connection.sendall(b"zVERSION\x00")
            version = _scanner_reply(connection, deadline).decode("ascii")
        match = re.fullmatch(r"ClamAV [^/\s]+/\d+/([^\r\n]+)", version)
        if match is None:
            raise ValueError("Missing signed database version")
        built_at = datetime.strptime(match[1], "%a %b %d %H:%M:%S %Y").replace(tzinfo=timezone.utc)
        age = datetime.now(timezone.utc) - built_at
        if not -timedelta(minutes=5) <= age <= timedelta(days=MAX_SIGNATURE_AGE_DAYS):
            raise ValueError("Scanner signatures outside freshness window")
        with socket.socket(socket.AF_UNIX) as connection, source.open("rb") as raw:
            connection.settimeout(_remaining(deadline))
            connection.connect(str(scanner))
            connection.sendall(b"zINSTREAM\x00")
            while block := raw.read(_BLOCK):
                connection.settimeout(_remaining(deadline))
                connection.sendall(struct.pack("!I", len(block)) + block)
            connection.settimeout(_remaining(deadline))
            connection.sendall(b"\x00\x00\x00\x00")
            verdict = _scanner_reply(connection, deadline)
    except (OSError, ValueError):
        raise ComparisonError(_SCAN_UNAVAILABLE, 503) from None
    if verdict.startswith(b"stream: ") and verdict.endswith(b" FOUND"):
        raise ComparisonError("The upload did not pass the malware scan.")
    if verdict != b"stream: OK":
        raise ComparisonError(_SCAN_UNAVAILABLE, 503)


def receive_artifacts(read: Callable[[int], bytes], root: Path) -> None:
    def exact(size: int) -> bytes:
        data = bytearray()
        while len(data) < size:
            block = read(size - len(data))
            if not block:
                raise ValueError("Truncated parser output")
            data.extend(block)
        return bytes(data)

    for name, limit in UPLOAD_ARTIFACTS:
        size, = struct.unpack("!I", exact(4))
        if size > limit:
            raise ValueError("Parser output oversized")
        if size:
            with (root / name).open("xb") as artifact:
                while size:
                    block = exact(min(size, _BLOCK))
                    artifact.write(block)
                    size -= len(block)
    if read(1):
        raise ValueError("Unexpected parser output")


@dataclass(frozen=True)
class IsolatedUploadWorker:
    scanner_socket: Path
    parser_image: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{0,254}", self.parser_image):
            raise ValueError("Choose a valid local Docker parser image name or ID.")

    def __call__(self, source: Path, suffix: str) -> None:
        _scan(self.scanner_socket, source)
        _parse_in_docker(self.parser_image, source, suffix)


def _parse_in_docker(image: str, source: Path, suffix: str) -> None:
    executable = shutil.which("docker")
    if executable is None:
        raise ComparisonError(_PARSER_UNAVAILABLE, 503)
    docker = [executable, "--host", "unix:///var/run/docker.sock"]
    name = "daa-upload-" + uuid4().hex
    options = [
        "create", "--name", name, "--rm", "-i", "--pull=never", "--network=none", "--read-only",
        "--user=65532:65532", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--ipc=none",
        "--memory=512m", "--memory-swap=512m", "--cpus=1", "--pids-limit=32", "--log-driver=none",
        "--workdir=/job", "--tmpfs=/job:rw,noexec,nosuid,nodev,size=64m,uid=65532,gid=65532,mode=0700",
        image, suffix,
    ]
    environment = {"PATH": os.defpath, "LC_ALL": "C"}
    quiet = {"env": environment, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    complete = False
    try:
        subprocess.run(docker + options, stdin=subprocess.DEVNULL, check=True, timeout=5, **quiet)
        deadline = monotonic() + 20
        with source.open("rb") as raw, selectors.DefaultSelector() as selector:
            with subprocess.Popen(docker + ["start", "-a", "-i", name], stdin=raw, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, env=environment) as process:
                assert process.stdout is not None
                selector.register(process.stdout, selectors.EVENT_READ)

                def read(size: int) -> bytes:
                    if not selector.select(_remaining(deadline)):
                        raise TimeoutError
                    return os.read(process.stdout.fileno(), size)

                try:
                    receive_artifacts(read, source.parent)
                    if process.wait(timeout=_remaining(deadline)) != 0:
                        raise ValueError("Parser did not finish")
                finally:
                    if process.poll() is None:
                        process.kill()
        complete = True
    except (OSError, ValueError, subprocess.SubprocessError):
        raise ComparisonError(_PARSER_UNAVAILABLE, 503) from None
    finally:
        if not complete:
            try:
                subprocess.run(docker + ["rm", "--force", name], stdin=subprocess.DEVNULL, timeout=4, **quiet)
            except (OSError, subprocess.TimeoutExpired):
                pass
