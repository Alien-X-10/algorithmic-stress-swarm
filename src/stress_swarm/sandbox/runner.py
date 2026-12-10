"""Docker compile & execution manager with ASan/UBSan + O2 dual compilation and strict isolation."""

from __future__ import annotations

import base64
import io
import json
import tarfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Literal

import docker
from docker.errors import APIError, DockerException, ImageNotFound

from stress_swarm.config import SwarmSettings, get_settings
from stress_swarm.sanitize import strip_code_fences
from stress_swarm.schemas import ExecutionResult, Verdict

CompileProfile = Literal["o2", "sanitizer"]

_SANDBOX_UID = 10001
_SANDBOX_GID = 10001
_ASAN_MARKERS = (
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "runtime error:",
    "SUMMARY: AddressSanitizer",
    "SUMMARY: UndefinedBehaviorSanitizer",
    "ERROR: AddressSanitizer",
)


class SandboxError(RuntimeError):
    """Raised when Docker daemon or sandbox container setup fails."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _build_tar_archive(files: dict[str, bytes]) -> bytes:
    """Create an in-memory POSIX tar archive owned by the non-root sandbox user."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for raw_name, content in files.items():
            name = raw_name.lstrip("/")
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            info.mode = 0o644
            info.uid = _SANDBOX_UID
            info.gid = _SANDBOX_GID
            tar.addfile(info, io.BytesIO(content))
    buf.seek(0)
    return buf.read()


def _extract_sanitizer_summary(stderr: str) -> str:
    """Extract the most informative ASan/UBSan diagnostic line."""
    for line in stderr.splitlines():
        if "SUMMARY:" in line or "runtime error:" in line or "ERROR:" in line:
            return line.strip()
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return lines[0] if lines else ""


def classify_execution(
    *,
    exit_code: int,
    stdout: str,
    stderr: str,
    elapsed_ms: float,
    timed_out: bool,
    profile: CompileProfile | None = None,
) -> ExecutionResult:
    """Map raw sandbox execution telemetry into a typed ``ExecutionResult``."""
    has_sanitizer_marker = any(marker in stderr for marker in _ASAN_MARKERS)
    sanitizer_exit = profile == "sanitizer" and exit_code in (77, 78, -6, 134, 139)

    if timed_out:
        return ExecutionResult(
            verdict=Verdict.TLE,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            elapsed_ms=elapsed_ms,
            timed_out=True,
        )

    if has_sanitizer_marker or sanitizer_exit:
        return ExecutionResult(
            verdict=Verdict.ASAN_UBSAN,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            elapsed_ms=elapsed_ms,
            timed_out=False,
            sanitizer_triggered=True,
            sanitizer_summary=_extract_sanitizer_summary(stderr)
            or f"Sanitizer aborted with exit code {exit_code}",
        )

    if exit_code == 137:
        return ExecutionResult(
            verdict=Verdict.MLE,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr or "Process killed with SIGKILL (exit 137, possible memory limit exceeded).",
            elapsed_ms=elapsed_ms,
            timed_out=False,
        )

    if exit_code != 0:
        return ExecutionResult(
            verdict=Verdict.RE,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            elapsed_ms=elapsed_ms,
            timed_out=False,
        )

    return ExecutionResult(
        verdict=Verdict.AC,
        exit_code=0,
        stdout=stdout,
        stderr=stderr,
        elapsed_ms=elapsed_ms,
        timed_out=False,
    )


class SandboxSession:
    """Reusable hardened container session for fast multi-test compilation & execution."""

    def __init__(self, container: Any, settings: SwarmSettings) -> None:
        self._container = container
        self._settings = settings
        self._run_seq = 0

    def stage_files(self, files: dict[str, str | bytes], dest_dir: str = "/work") -> None:
        """Copy text/binary files into the read-only container's writable tmpfs workspace."""
        encoded: dict[str, bytes] = {}
        for name, content in files.items():
            encoded[name] = content.encode("utf-8") if isinstance(content, str) else content
        archive = _build_tar_archive(encoded)
        b64 = base64.b64encode(archive).decode("ascii")

        chunk_size = 49_152
        if len(b64) <= chunk_size:
            script = (
                "import base64,io,sys,tarfile;"
                "tf=tarfile.open(fileobj=io.BytesIO(base64.b64decode(sys.argv[1])),mode='r:*');"
                "tf.extractall(sys.argv[2],filter='data')"
            )
            res = self._container.exec_run(["python3", "-c", script, b64, dest_dir], demux=True)
            if res.exit_code != 0:
                _, err_b = res.output
                raise SandboxError(
                    f"Failed to stage files in {dest_dir}: {(err_b or b'').decode('utf-8', 'replace')}"
                )
            return

        self._run_seq += 1
        tmp_b64 = f"/tmp/.stage_{self._run_seq}.b64"
        for i in range(0, len(b64), chunk_size):
            chunk = b64[i : i + chunk_size]
            mode = "w" if i == 0 else "a"
            write_script = (
                "import sys;"
                "f=open(sys.argv[1],sys.argv[2],encoding='ascii');"
                "f.write(sys.argv[3]);f.close()"
            )
            res = self._container.exec_run(["python3", "-c", write_script, tmp_b64, mode, chunk], demux=True)
            if res.exit_code != 0:
                _, err_b = res.output
                raise SandboxError(
                    f"Failed writing staged archive chunk: {(err_b or b'').decode('utf-8', 'replace')}"
                )

        extract_script = (
            "import base64,io,os,sys,tarfile;"
            "raw=open(sys.argv[1],'r',encoding='ascii').read();"
            "os.remove(sys.argv[1]);"
            "tf=tarfile.open(fileobj=io.BytesIO(base64.b64decode(raw)),mode='r:*');"
            "tf.extractall(sys.argv[2],filter='data')"
        )
        res = self._container.exec_run(["python3", "-c", extract_script, tmp_b64, dest_dir], demux=True)
        if res.exit_code != 0:
            _, err_b = res.output
            raise SandboxError(
                f"Failed extracting staged archive in {dest_dir}: {(err_b or b'').decode('utf-8', 'replace')}"
            )

    def _exec_wrapped(
        self,
        cmd: list[str],
        *,
        stdin_data: str = "",
        timeout_ms: int,
        cwd: str = "/work",
    ) -> dict[str, Any]:
        """Run a command inside ``sandbox_exec.py`` and return its parsed JSON telemetry."""
        stdin_b64 = base64.b64encode(stdin_data.encode("utf-8")).decode("ascii")
        if len(stdin_b64) <= 49_152:
            wrapped_cmd = [
                "python3",
                "/usr/local/bin/sandbox_exec.py",
                "--timeout-ms",
                str(timeout_ms),
                "--stdin-b64",
                stdin_b64,
                "--cwd",
                cwd,
                "--",
                *cmd,
            ]
        else:
            self._run_seq += 1
            stdin_name = f".stdin_{self._run_seq}.txt"
            self.stage_files({stdin_name: stdin_data}, dest_dir="/work")
            stdin_path = f"/work/{stdin_name}"
            wrapped_cmd = [
                "python3",
                "/usr/local/bin/sandbox_exec.py",
                "--timeout-ms",
                str(timeout_ms),
                "--stdin-file",
                stdin_path,
                "--cleanup-stdin",
                "--cwd",
                cwd,
                "--",
                *cmd,
            ]

        result = self._container.exec_run(wrapped_cmd, demux=True)
        stdout_bytes, stderr_bytes = result.output
        raw_out = (stdout_bytes or b"").decode("utf-8", errors="replace").strip()
        raw_err = (stderr_bytes or b"").decode("utf-8", errors="replace").strip()

        if not raw_out:
            raise SandboxError(
                f"Sandbox wrapper returned empty output (exit={result.exit_code}): {raw_err}"
            )
        try:
            return json.loads(raw_out)
        except json.JSONDecodeError as exc:
            raise SandboxError(
                f"Malformed sandbox wrapper JSON: {raw_out!r} (stderr={raw_err!r})"
            ) from exc

    def compile_cpp(
        self,
        name: str,
        source_code: str,
        *,
        profile: CompileProfile = "o2",
    ) -> tuple[str, ExecutionResult]:
        """Compile C++20 source inside the sandbox; returns ``(binary_path, ExecutionResult)``."""
        clean_code = strip_code_fences(source_code, preferred_language="cpp")
        src_filename = f"{name}_{profile}.cpp"
        bin_path = f"/work/{name}_{profile}.bin"
        self.stage_files({src_filename: clean_code}, dest_dir="/work")

        if profile == "sanitizer":
            # Disable PIE so ASan shadow mappings do not collide with high-entropy ASLR
            # bases on Linux 6.x / WSL2 kernels inside non-privileged containers.
            flags = [
                "-std=c++20",
                "-O1",
                "-g",
                "-no-pie",
                "-fno-pie",
                "-fno-omit-frame-pointer",
                "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all",
                "-Wall",
                "-Wextra",
            ]
        else:
            flags = ["-std=c++20", "-O2", "-Wall", "-Wextra"]

        compile_timeout_ms = int(self._settings.sandbox_compile_timeout_seconds * 1000)
        raw = self._exec_wrapped(
            ["g++", *flags, "-o", bin_path, f"/work/{src_filename}"],
            timeout_ms=compile_timeout_ms,
        )
        if raw["timed_out"]:
            return bin_path, ExecutionResult(
                verdict=Verdict.CE,
                exit_code=raw["exit_code"],
                stdout=raw["stdout"],
                stderr=f"Compilation timed out after {compile_timeout_ms} ms.\n{raw['stderr']}",
                elapsed_ms=raw["elapsed_ms"],
                timed_out=True,
            )
        if raw["exit_code"] != 0:
            return bin_path, ExecutionResult(
                verdict=Verdict.CE,
                exit_code=raw["exit_code"],
                stdout=raw["stdout"],
                stderr=raw["stderr"],
                elapsed_ms=raw["elapsed_ms"],
                timed_out=False,
            )
        return bin_path, ExecutionResult(
            verdict=Verdict.AC,
            exit_code=0,
            stdout=raw["stdout"],
            stderr=raw["stderr"],
            elapsed_ms=raw["elapsed_ms"],
            timed_out=False,
        )

    def compile_cpp_dual(
        self,
        name: str,
        source_code: str,
    ) -> tuple[tuple[str, ExecutionResult], tuple[str, ExecutionResult]]:
        """Compile both ASan/UBSan binary and ``-O2`` timing binary."""
        asan_res = self.compile_cpp(name, source_code, profile="sanitizer")
        if not asan_res[1].ok:
            return asan_res, (f"/work/{name}_o2.bin", asan_res[1])
        o2_res = self.compile_cpp(name, source_code, profile="o2")
        return asan_res, o2_res

    def run_binary(
        self,
        binary_path: str,
        *,
        stdin_data: str = "",
        timeout_ms: int | None = None,
        profile: CompileProfile | None = None,
    ) -> ExecutionResult:
        """Execute a compiled binary inside the sandbox with timeout & sanitizer capture."""
        effective_timeout = timeout_ms or self._settings.sandbox_time_limit_ms
        raw = self._exec_wrapped(
            [binary_path],
            stdin_data=stdin_data,
            timeout_ms=effective_timeout,
        )
        return classify_execution(
            exit_code=raw["exit_code"],
            stdout=raw["stdout"],
            stderr=raw["stderr"],
            elapsed_ms=raw["elapsed_ms"],
            timed_out=raw["timed_out"],
            profile=profile,
        )

    def stage_python(self, name: str, source_code: str) -> str:
        """Write Python 3.12 code inside the sandbox workspace and return its path."""
        clean_code = strip_code_fences(source_code, preferred_language="python")
        filename = f"{name}.py" if not name.endswith(".py") else name
        self.stage_files({filename: clean_code}, dest_dir="/work")
        return f"/work/{filename}"

    def run_python_staged(
        self,
        script_path: str,
        *,
        args: list[str] | None = None,
        stdin_data: str = "",
        timeout_ms: int | None = None,
    ) -> ExecutionResult:
        """Execute a staged Python 3.12 script in isolated mode (``python3 -I``)."""
        effective_timeout = timeout_ms or self._settings.sandbox_time_limit_ms
        cmd = ["python3", "-I", script_path, *(args or [])]
        raw = self._exec_wrapped(cmd, stdin_data=stdin_data, timeout_ms=effective_timeout)
        return classify_execution(
            exit_code=raw["exit_code"],
            stdout=raw["stdout"],
            stderr=raw["stderr"],
            elapsed_ms=raw["elapsed_ms"],
            timed_out=raw["timed_out"],
            profile=None,
        )

    def run_raw_command(
        self,
        cmd: list[str],
        *,
        stdin_data: str = "",
        timeout_ms: int = 2000,
    ) -> ExecutionResult:
        """Execute an arbitrary command inside the hardened container (for diagnostics/tests)."""
        raw = self._exec_wrapped(cmd, stdin_data=stdin_data, timeout_ms=timeout_ms)
        return classify_execution(
            exit_code=raw["exit_code"],
            stdout=raw["stdout"],
            stderr=raw["stderr"],
            elapsed_ms=raw["elapsed_ms"],
            timed_out=raw["timed_out"],
            profile=None,
        )


class DockerSandbox:
    """Manages hardened network-disabled Docker containers for untrusted code execution."""

    def __init__(
        self,
        settings: SwarmSettings | None = None,
        client: docker.DockerClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client

    def _get_client(self) -> docker.DockerClient:
        if self._client is None:
            try:
                self._client = docker.from_env()
                self._client.ping()
            except DockerException as exc:
                raise SandboxError(
                    "Unable to connect to Docker daemon. Ensure Docker Desktop / engine is running."
                ) from exc
        return self._client

    def build_image(self, *, nocache: bool = False) -> str:
        """Build the hardened sandbox image from ``docker/Dockerfile.sandbox``."""
        client = self._get_client()
        root = _repo_root()
        dockerfile_rel = "docker/Dockerfile.sandbox"
        if not (root / dockerfile_rel).exists():
            raise SandboxError(f"Sandbox Dockerfile missing at {root / dockerfile_rel}")
        try:
            image, _ = client.images.build(
                path=str(root),
                dockerfile=dockerfile_rel,
                tag=self._settings.sandbox_image,
                rm=True,
                nocache=nocache,
            )
            return str(image.id)
        except (DockerException, APIError) as exc:
            raise SandboxError(f"Failed to build sandbox image: {exc}") from exc

    def ensure_image(self) -> None:
        """Ensure the hardened sandbox image exists locally, building it if absent."""
        client = self._get_client()
        try:
            client.images.get(self._settings.sandbox_image)
        except ImageNotFound:
            self.build_image()
        except DockerException as exc:
            raise SandboxError(f"Error inspecting sandbox image: {exc}") from exc

    @contextmanager
    def session(self) -> Iterator[SandboxSession]:
        """Open a hardened ephemeral container session and guarantee teardown on exit."""
        self.ensure_image()
        client = self._get_client()
        container_name = f"stress-swarm-{uuid.uuid4().hex[:12]}"
        container = None
        try:
            container = client.containers.create(
                image=self._settings.sandbox_image,
                name=container_name,
                command=["sleep", "3600"],
                detach=True,
                network_disabled=True,
                cap_drop=["ALL"],
                security_opt=["no-new-privileges:true"],
                read_only=True,
                user=f"{_SANDBOX_UID}:{_SANDBOX_GID}",
                mem_limit=self._settings.sandbox_memory_limit,
                memswap_limit=self._settings.sandbox_memory_limit,
                nano_cpus=self._settings.sandbox_cpu_quota_nanos,
                pids_limit=self._settings.sandbox_pids_limit,
                tmpfs={
                    "/work": f"rw,exec,nosuid,nodev,size=128m,uid={_SANDBOX_UID},gid={_SANDBOX_GID}",
                    "/tmp": f"rw,nosuid,nodev,noexec,size=64m,uid={_SANDBOX_UID},gid={_SANDBOX_GID}",
                },
            )
            container.start()
            yield SandboxSession(container, self._settings)
        except DockerException as exc:
            raise SandboxError(f"Sandbox container failure: {exc}") from exc
        finally:
            if container is not None:
                with suppress(DockerException):
                    container.remove(force=True)

    def compile_and_run_cpp(
        self,
        source_code: str,
        *,
        stdin_data: str = "",
        profile: CompileProfile = "sanitizer",
        timeout_ms: int | None = None,
    ) -> ExecutionResult:
        """Compile and run a single C++20 program inside a fresh isolated container."""
        with self.session() as sess:
            bin_path, compile_res = sess.compile_cpp("main", source_code, profile=profile)
            if not compile_res.ok:
                return compile_res
            return sess.run_binary(
                bin_path,
                stdin_data=stdin_data,
                timeout_ms=timeout_ms,
                profile=profile,
            )

    def run_python(
        self,
        source_code: str,
        *,
        stdin_data: str = "",
        args: list[str] | None = None,
        timeout_ms: int | None = None,
    ) -> ExecutionResult:
        """Run a single Python 3.12 script inside a fresh isolated container."""
        with self.session() as sess:
            script_path = sess.stage_python("main.py", source_code)
            return sess.run_python_staged(
                script_path,
                args=args,
                stdin_data=stdin_data,
                timeout_ms=timeout_ms,
            )
